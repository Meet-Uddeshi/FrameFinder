/**
 * Backend API Server - Video Analysis Platform
 *
 * This is the main Express HTTP server that serves as the API gateway for
 * the video analysis platform. It handles video uploads with file-path-based
 * deduplication, status queries, and search proxy endpoints.
 *
 * Architecture Role: Thin controller layer. All business logic is delegated
 * to service modules (DeduplicationService) and external microservices
 * (Pipeline, Text Embedding, Prompt Service). Route handlers perform only
 * input parsing, validation, delegation, and response formatting.
 *
 * Key Responsibilities:
 *   - POST /api/upload  -- Accept video, deduplicate via path hash, enqueue.
 *   - GET  /api/videos/:id -- Return processing status for a given video.
 *   - POST /api/search  -- Proxy search queries to the embedding service.
 *   - POST /api/prompt_search -- Proxy queries to the prompt service.
 */

'use strict';

require('dotenv').config();

// Critical Environment Check -- fail fast if credentials are missing
if (!process.env.POSTGRES_PASSWORD) {
    console.error('[CRITICAL] POSTGRES_PASSWORD is not set. Check your .env file.');
    process.exit(1);
}

const express = require('express');
const multer = require('multer');
const { Pool } = require('pg');
const { createClient } = require('redis');
const axios = require('axios');
const fs = require('fs');
const path = require('path');
const cors = require('cors');
const { getVideoDurationInSeconds } = require('get-video-duration');

// Internal utilities
const logger = require('./utils/logger');
const DeduplicationService = require('./utils/duplication');
const COMPONENT = 'SERVER';

const app = express();
const port = process.env.PORT || 3000;

// ---------------------------------------------------------------------------
// Middleware
// ---------------------------------------------------------------------------
app.use(cors());
app.use(express.json());

// Request-level logging middleware -- logs every inbound request
app.use((req, res, next) => {
    logger.info(`Incoming ${req.method} ${req.originalUrl} from IP: ${req.ip}`, COMPONENT);
    next();
});

// ---------------------------------------------------------------------------
// Database Connection
// ---------------------------------------------------------------------------
const pool = new Pool({
    connectionString: process.env.DATABASE_URL,
});

// ---------------------------------------------------------------------------
// Redis Connection
// ---------------------------------------------------------------------------
const redisClient = createClient({
    url: process.env.REDIS_URL || 'redis://localhost:6379',
});
redisClient.connect()
    .then(() => logger.info('Connected to Redis', COMPONENT))
    .catch(err => logger.error(`Redis Connection Error: ${err.message}`, COMPONENT));

// ---------------------------------------------------------------------------
// Storage Configuration
// ---------------------------------------------------------------------------
const storageDir = path.join(__dirname, '../storage/raw');
if (!fs.existsSync(storageDir)) {
    fs.mkdirSync(storageDir, { recursive: true });
}

const storage = multer.diskStorage({
    destination: (_req, _file, cb) => {
        cb(null, storageDir);
    },
    filename: (_req, file, cb) => {
        // Temporary filename; will be renamed to hash-based name after dedup check
        cb(null, `${Date.now()}-${file.originalname}`);
    },
});
const upload = multer({ storage });

// ---------------------------------------------------------------------------
// Route: Upload Video
// ---------------------------------------------------------------------------
app.post('/api/upload', upload.single('video'), async (req, res) => {
    if (!req.file) {
        logger.warn('Upload attempt with no file attached', COMPONENT);
        return res.status(400).json({ error: 'No file uploaded' });
    }

    const tempPath = req.file.path;
    const originalName = req.file.originalname;
    const fileSize = req.file.size;

    logger.info(
        `File received: name="${originalName}", size=${fileSize} bytes, temp="${tempPath}"`,
        COMPONENT,
    );

    try {
        // Step 1: Compute the deduplication hash from the original filename.
        // The hash is deterministic: re-uploading the same filename yields
        // the same hash, regardless of where the file is ultimately stored.
        const ext = path.extname(originalName);
        const baseName = path.basename(originalName, ext);
        const canonicalName = `${baseName}${ext}`;
        const pathHash = DeduplicationService.calculatePathHash(
            path.join(storageDir, canonicalName),
        );
        logger.info(`Path hash calculated: ${pathHash} for file: ${canonicalName}`, COMPONENT);

        // Step 2: Check for existing duplicate in the database.
        logger.debug('Querying database for duplicate hash...', COMPONENT);
        const existing = await pool.query(
            'SELECT id, status FROM videos WHERE file_hash = $1',
            [pathHash],
        );

        if (existing.rows.length > 0) {
            // Duplicate detected -- clean up the temporary upload
            fs.unlinkSync(tempPath);
            const existingVideo = existing.rows[0];
            logger.info(
                `Duplicate detected: existing Video ID=${existingVideo.id}, status=${existingVideo.status}. Temp file deleted.`,
                COMPONENT,
            );
            return res.status(200).json({
                message: 'Video already exists',
                video_id: existingVideo.id,
                status: existingVideo.status,
            });
        }

        // Step 3: Create the video record in the database (with a temp path).
        // We need the auto-generated videoId before we can build the final
        // storage path under raw/{videoId}/.
        logger.debug('Inserting new video record into database...', COMPONENT);
        const insertQuery = `
            INSERT INTO videos (file_hash, file_path, status)
            VALUES ($1, $2, $3)
            RETURNING id
        `;

        let videoId;
        try {
            const newVideo = await pool.query(insertQuery, [pathHash, tempPath, 'PENDING']);
            videoId = newVideo.rows[0].id;
            logger.info(`Database record created: Video ID=${videoId}, hash=${pathHash}`, COMPONENT);
        } catch (dbError) {
            logger.error(`Database INSERT failed: ${dbError.message}`, COMPONENT);
            throw dbError;
        }

        // Step 4: Move the temp file to its permanent per-video subdirectory.
        // Structure: storage/raw/{videoId}/{originalFilename}
        const videoDir = path.join(storageDir, String(videoId));
        if (!fs.existsSync(videoDir)) {
            fs.mkdirSync(videoDir, { recursive: true });
        }
        const finalPath = path.join(videoDir, canonicalName);
        fs.renameSync(tempPath, finalPath);
        logger.info(`File stored permanently at: ${finalPath}`, COMPONENT);

        // Step 5: Update the database record with the final storage path.
        await pool.query('UPDATE videos SET file_path = $1 WHERE id = $2', [finalPath, videoId]);
        logger.debug(`Updated file_path in DB for Video ID=${videoId}`, COMPONENT);

        // Step 6: Calculate video duration, create chunks, and enqueue jobs.
        try {
            const duration = await getVideoDurationInSeconds(finalPath);
            logger.info(`Video duration: ${duration.toFixed(2)}s for Video ID=${videoId}`, COMPONENT);

            const CHUNK_SIZE = 300; // 5-minute chunks
            const totalChunks = Math.ceil(duration / CHUNK_SIZE);
            logger.info(
                `Splitting into ${totalChunks} chunk(s) of ${CHUNK_SIZE}s each`,
                COMPONENT,
            );

            for (let i = 0; i < totalChunks; i++) {
                const startTime = i * CHUNK_SIZE;
                const endTime = Math.min((i + 1) * CHUNK_SIZE, duration);

                // Insert chunk record into database
                const chunkQuery = `
                    INSERT INTO video_chunks (video_id, chunk_index, start_time, end_time, status)
                    VALUES ($1, $2, $3, $4, $5)
                    RETURNING id
                `;
                const chunkRes = await pool.query(
                    chunkQuery,
                    [videoId, i, startTime, endTime, 'PENDING'],
                );
                const chunkId = chunkRes.rows[0].id;

                // Enqueue the chunk processing job in Redis
                const jobPayload = {
                    job_type: 'chunk',
                    video_id: videoId,
                    chunk_id: chunkId,
                    file_path: finalPath,
                    start_time: startTime,
                    end_time: endTime,
                };
                await redisClient.lPush(
                    'video_processing_queue',
                    JSON.stringify(jobPayload),
                );

                logger.info(
                    `Enqueued chunk ${i}/${totalChunks - 1} (ID=${chunkId}) range=${startTime}-${endTime}s for Video ${videoId}`,
                    COMPONENT,
                );
            }

            logger.info(
                `Upload complete: Video ID=${videoId}, ${totalChunks} chunk(s) enqueued`,
                COMPONENT,
            );

            // Step 7: Return 202 Accepted
            return res.status(202).json({
                message: 'Video accepted for distributed processing',
                video_id: videoId,
                chunks_created: totalChunks,
                status: 'PENDING',
            });

        } catch (chunkError) {
            logger.error(
                `Chunking/enqueue failed for Video ID=${videoId}: ${chunkError.message}`,
                COMPONENT,
            );
            // Mark the video as failed in the database
            await pool.query("UPDATE videos SET status = 'FAILED' WHERE id = $1", [videoId]);
            throw chunkError;
        }

    } catch (error) {
        logger.error(`Upload processing error: ${error.message}`, COMPONENT);
        // Clean up the temp file if it still exists
        if (fs.existsSync(tempPath)) {
            fs.unlinkSync(tempPath);
            logger.debug('Cleaned up temp file after error', COMPONENT);
        }
        return res.status(500).json({ error: 'Internal Server Error' });
    }
});

// ---------------------------------------------------------------------------
// Route: Get Video Status
// ---------------------------------------------------------------------------
app.get('/api/videos/:id', async (req, res) => {
    try {
        const { id } = req.params;
        logger.debug(`Status check requested for Video ID: ${id}`, COMPONENT);

        const result = await pool.query(
            'SELECT id, status, created_at FROM videos WHERE id = $1',
            [id],
        );

        if (result.rows.length === 0) {
            logger.warn(`Video not found: ID=${id}`, COMPONENT);
            return res.status(404).json({ error: 'Video not found' });
        }

        logger.info(`Status returned for Video ID=${id}: ${result.rows[0].status}`, COMPONENT);
        return res.json(result.rows[0]);
    } catch (error) {
        logger.error(`Database error on status check: ${error.message}`, COMPONENT);
        return res.status(500).json({ error: 'Database Error' });
    }
});

// ---------------------------------------------------------------------------
// Route: List All Videos (with chunk progress)
// ---------------------------------------------------------------------------
app.get('/api/videos', async (_req, res) => {
    try {
        logger.debug('Fetching all videos with chunk progress', COMPONENT);

        // LEFT JOIN video_chunks to compute processing progress as a percentage.
        // total_chunks = total chunk rows; completed_chunks = chunks with status 'COMPLETED'.
        const result = await pool.query(`
            SELECT
                v.id,
                v.file_hash,
                v.file_path,
                v.status,
                v.created_at,
                COUNT(vc.id)::int AS total_chunks,
                COUNT(CASE WHEN vc.status = 'COMPLETED' THEN 1 END)::int AS completed_chunks
            FROM videos v
            LEFT JOIN video_chunks vc ON v.id = vc.video_id
            GROUP BY v.id
            ORDER BY v.created_at DESC
        `);

        logger.info(`Returned ${result.rows.length} video(s) with chunk progress`, COMPONENT);
        return res.json(result.rows);
    } catch (error) {
        logger.error(`Database error on video list: ${error.message}`, COMPONENT);
        return res.status(500).json({ error: 'Database Error' });
    }
});

// ---------------------------------------------------------------------------
// Route: Delete Video (cascade: segments, chunks, file)
// ---------------------------------------------------------------------------
app.delete('/api/videos/:id', async (req, res) => {
    const { id } = req.params;
    logger.info(`Delete requested for Video ID: ${id}`, COMPONENT);

    const client = await pool.connect();
    try {
        await client.query('BEGIN');

        // Fetch file path before deletion so we can remove the physical file.
        const videoResult = await client.query(
            'SELECT file_path FROM videos WHERE id = $1',
            [id],
        );
        if (videoResult.rows.length === 0) {
            await client.query('ROLLBACK');
            logger.warn(`Delete failed: Video ID=${id} not found`, COMPONENT);
            return res.status(404).json({ error: 'Video not found' });
        }
        const filePath = videoResult.rows[0].file_path;

        // Cascade delete: segments -> chunks -> video
        await client.query('DELETE FROM video_segments WHERE video_id = $1', [id]);
        await client.query('DELETE FROM video_chunks WHERE video_id = $1', [id]);
        await client.query('DELETE FROM videos WHERE id = $1', [id]);

        await client.query('COMMIT');

        // Remove physical file from disk (best-effort, non-blocking).
        if (filePath && fs.existsSync(filePath)) {
            fs.unlinkSync(filePath);
            logger.info(`Physical file deleted: ${filePath}`, COMPONENT);
        }

        logger.info(`Video ID=${id} fully deleted (segments, chunks, file)`, COMPONENT);
        return res.status(204).send();
    } catch (error) {
        await client.query('ROLLBACK');
        logger.error(`Delete failed for Video ID=${id}: ${error.message}`, COMPONENT);
        return res.status(500).json({ error: 'Internal Server Error' });
    } finally {
        client.release();
    }
});

// ---------------------------------------------------------------------------
// Route: Reprocess Video (reset status, re-chunk, re-enqueue)
// ---------------------------------------------------------------------------
app.post('/api/videos/:id/reprocess', async (req, res) => {
    const { id } = req.params;
    logger.info(`Reprocess requested for Video ID: ${id}`, COMPONENT);

    const client = await pool.connect();
    try {
        await client.query('BEGIN');

        // Validate video exists and retrieve file path.
        const videoResult = await client.query(
            'SELECT file_path, status FROM videos WHERE id = $1',
            [id],
        );
        if (videoResult.rows.length === 0) {
            await client.query('ROLLBACK');
            logger.warn(`Reprocess failed: Video ID=${id} not found`, COMPONENT);
            return res.status(404).json({ error: 'Video not found' });
        }

        const filePath = videoResult.rows[0].file_path;
        if (!fs.existsSync(filePath)) {
            await client.query('ROLLBACK');
            logger.error(`Reprocess failed: file missing at ${filePath}`, COMPONENT);
            return res.status(404).json({ error: 'Video file not found on disk' });
        }

        // Clear previous processing artifacts.
        await client.query(
            `INSERT INTO video_chunks (video_id, chunk_index, start_time, end_time, status)
                VALUES ($1, $2, $3, $4, $5)
                RETURNING id`,
            [id, i, startTime, endTime, 'PENDING'],
        );

        await client.query('COMMIT');

        // Re-chunk and enqueue (same logic as upload).
        const duration = await getVideoDurationInSeconds(filePath);
        const CHUNK_SIZE = 300;
        const totalChunks = Math.ceil(duration / CHUNK_SIZE);
        logger.info(
            `Reprocess: Video ID=${id}, duration=${duration.toFixed(2)}s, ${totalChunks} chunk(s)`,
            COMPONENT,
        );

        for (let i = 0; i < totalChunks; i++) {
            const startTime = i * CHUNK_SIZE;
            const endTime = Math.min((i + 1) * CHUNK_SIZE, duration);

            const chunkQuery = `
                INSERT INTO video_chunks (video_id, chunk_index, start_time, end_time, status)
                VALUES ($1, $2, $3, $4, $5)
                RETURNING id
            `;
            const chunkRes = await pool.query(
                chunkQuery,
                [id, i, startTime, endTime, 'PENDING'],
            );
            const chunkId = chunkRes.rows[0].id;

            const jobPayload = {
                job_type: 'chunk',
                video_id: id,
                chunk_id: chunkId,
                file_path: filePath,
                start_time: startTime,
                end_time: endTime,
            };
            await redisClient.lPush(
                'video_processing_queue',
                JSON.stringify(jobPayload),
            );

            logger.info(
                `Reprocess: Enqueued chunk ${i}/${totalChunks - 1} (ID=${chunkId}) for Video ${id}`,
                COMPONENT,
            );
        }

        logger.info(`Reprocess complete: Video ID=${id}, ${totalChunks} chunk(s) enqueued`, COMPONENT);
        return res.status(202).json({
            message: 'Video reprocessing started',
            video_id: id,
            chunks_created: totalChunks,
            status: 'PENDING',
        });
    } catch (error) {
        await client.query('ROLLBACK').catch(() => { });
        logger.error(`Reprocess failed for Video ID=${id}: ${error.message}`, COMPONENT);
        return res.status(500).json({ error: 'Internal Server Error' });
    } finally {
        client.release();
    }
});

// ---------------------------------------------------------------------------
// Route: Search Proxy (Text Embedding Service)
// Forwards { query, video_id?, limit? } to the prompt_and_embeddings service.
// ---------------------------------------------------------------------------
app.post('/api/search', async (req, res) => {
    try {
        const { query, video_id, limit } = req.body;
        if (!query) {
            return res.status(400).json({ error: 'Query is required' });
        }

        const searchUrl = process.env.TEXT_EMBEDDING_API_URL || 'http://localhost:8002/search';
        logger.info(
            `Proxying search query to ${searchUrl} (video_id=${video_id || 'all'})`,
            COMPONENT,
        );

        const response = await axios.post(searchUrl, { query, video_id, limit });
        logger.debug(`Search proxy response status: ${response.status}`, COMPONENT);
        return res.json(response.data);
    } catch (error) {
        logger.error(`Search proxy error: ${error.message}`, COMPONENT);
        return res.status(500).json({ error: 'Search Service Unavailable' });
    }
});

// ---------------------------------------------------------------------------
// Route: Prompt & Embedding Search Proxy
// ---------------------------------------------------------------------------
app.post('/api/prompt_search', async (req, res) => {
    try {
        const { query, limit } = req.body;
        if (!query) {
            return res.status(400).json({ error: 'Query is required' });
        }

        const searchUrl = process.env.PROMPT_SERVICE_URL || 'http://localhost:8003/search';
        logger.info(`Proxying prompt search query to ${searchUrl}`, COMPONENT);

        const response = await axios.post(searchUrl, { query, limit });
        logger.debug(`Prompt search proxy response status: ${response.status}`, COMPONENT);
        return res.json(response.data);
    } catch (error) {
        logger.error(`Prompt search proxy error: ${error.message}`, COMPONENT);
        return res.status(500).json({ error: 'Prompt Service Unavailable' });
    }
});

// ---------------------------------------------------------------------------
// Server Startup
// ---------------------------------------------------------------------------
app.listen(port, () => {
    logger.info(`Backend Server started on port ${port}`, COMPONENT);
});