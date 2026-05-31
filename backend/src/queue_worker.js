/**
 * Queue Worker - Redis Job Consumer for Video Processing
 *
 * This worker continuously polls a Redis queue for video chunk processing
 * jobs and dispatches them to the Pipeline API via HTTP. It handles job
 * lifecycle management (status transitions) in PostgreSQL and provides
 * detailed, file-persisted logging for operational monitoring.
 *
 * Architecture Role: Background consumer process. Runs independently of the
 * API server (server.js), connected via the shared Redis queue and PostgreSQL
 * database. Follows the thin-controller pattern -- parsing and delegation only.
 */

'use strict';

require('dotenv').config();

// Critical Environment Check -- fail fast if credentials are missing
if (!process.env.POSTGRES_PASSWORD) {
    console.error('[CRITICAL] POSTGRES_PASSWORD is not set. Check your .env file.');
    process.exit(1);
}

const { createClient } = require('redis');
const { Pool } = require('pg');
const axios = require('axios');
const logger = require('./utils/logger');

const COMPONENT = 'WORKER';
const PIPELINE_API_URL = process.env.PIPELINE_API_URL || 'http://localhost:8001';

const redisClient = createClient({
    url: process.env.REDIS_URL || 'redis://localhost:6379',
});

const pool = new Pool({
    connectionString: process.env.DATABASE_URL,
});

/**
 * Processes a single job popped from the Redis queue.
 *
 * Parses the JSON payload, validates the job type, updates database status
 * to PROCESSING, dispatches to the Pipeline API, and logs every lifecycle
 * event with elapsed time for operational monitoring.
 *
 * @param {string} jobData - Raw JSON string from the Redis queue.
 * @returns {Promise<void>}
 */
async function processJob(jobData) {
    const jobStartTime = Date.now();

    // Attempt to parse the job payload
    let job;
    try {
        job = JSON.parse(jobData);
        logger.debug(`Job payload parsed successfully: ${JSON.stringify(job)}`, COMPONENT);
    } catch (parseError) {
        logger.error(`Failed to parse job data: ${jobData} -- Error: ${parseError.message}`, COMPONENT);
        return;
    }

    const { job_type, video_id, chunk_id, file_path, start_time, end_time } = job;

    if (job_type !== 'chunk') {
        logger.warn(`Unknown job type received: "${job_type}". Skipping.`, COMPONENT);
        return;
    }

    logger.info(
        `Processing CHUNK: video_id=${video_id}, chunk_id=${chunk_id}, range=${start_time}-${end_time}s, file="${file_path}"`,
        COMPONENT,
    );

    try {
        // Step 1: Transition chunk and video status to PROCESSING in the database
        logger.debug(`Updating chunk ${chunk_id} and video ${video_id} status to PROCESSING...`, COMPONENT);
        await pool.query(
            'UPDATE video_chunks SET status = $1, updated_at = NOW() WHERE id = $2',
            ['PROCESSING', chunk_id],
        );
        await pool.query(
            "UPDATE videos SET status = 'PROCESSING' WHERE id = $1 AND status NOT IN ('COMPLETED', 'FAILED')",
            [video_id],
        );
        logger.info(`Chunk ${chunk_id} and video ${video_id} status updated to PROCESSING`, COMPONENT);

        // Step 2: Dispatch the chunk to the Pipeline API for analysis
        const pipelineUrl = `${PIPELINE_API_URL}/ingest/chunk`;
        logger.info(`Dispatching chunk ${chunk_id} to Pipeline API at ${pipelineUrl}`, COMPONENT);

        try {
            const response = await axios.post(pipelineUrl, {
                video_id,
                chunk_id,
                file_path,
                start_time,
                end_time,
            });

            if (response.status === 202) {
                const elapsed = Date.now() - jobStartTime;
                logger.info(
                    `Pipeline accepted chunk ${chunk_id} (HTTP 202). Elapsed: ${elapsed}ms`,
                    COMPONENT,
                );
            } else {
                // Non-202 success codes are unexpected -- treat as errors
                throw new Error(`Pipeline API returned unexpected status ${response.status}`);
            }
        } catch (apiError) {
            logger.error(
                `Pipeline API dispatch failed for chunk ${chunk_id}: ${apiError.message}`,
                COMPONENT,
            );
            throw apiError;
        }

    } catch (error) {
        const elapsed = Date.now() - jobStartTime;
        logger.error(
            `Job failed for chunk ${chunk_id} after ${elapsed}ms: ${error.message}`,
            COMPONENT,
        );

        // Best-effort attempt to mark the chunk as FAILED in the database
        try {
            await pool.query(
                'UPDATE video_chunks SET status = $1, updated_at = NOW() WHERE id = $2',
                ['FAILED', chunk_id],
            );
            logger.info(`Chunk ${chunk_id} status updated to FAILED in database`, COMPONENT);
        } catch (dbErr) {
            logger.error(
                `Failed to update FAILED status for chunk ${chunk_id}: ${dbErr.message}`,
                COMPONENT,
            );
        }
    }
}

/**
 * Main worker loop. Connects to Redis and continuously blocks on the
 * processing queue, dispatching each job as it arrives.
 *
 * Implements a 5-second backoff on transient errors to avoid tight
 * retry loops that could overwhelm Redis or the database.
 *
 * @returns {Promise<void>} Never resolves under normal operation.
 */
async function startWorker() {
    await redisClient.connect();
    logger.info('Worker connected to Redis. Waiting for jobs on "video_processing_queue"...', COMPONENT);

    while (true) {
        try {
            // Blocking pop from the right end of the queue (FIFO ordering)
            const result = await redisClient.brPop('video_processing_queue', 0);
            if (result) {
                logger.debug('Job received from queue, processing...', COMPONENT);
                await processJob(result.element);
            }
        } catch (error) {
            logger.error(`Worker loop error: ${error.message}. Backing off for 5s...`, COMPONENT);
            await new Promise(resolve => setTimeout(resolve, 5000));
        }
    }
}

startWorker();