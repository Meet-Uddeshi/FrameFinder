/**
 * Deduplication Service - File Path Based Hashing
 *
 * This module provides deterministic deduplication by hashing the normalized
 * absolute file path using SHA-256. The hash is path-based (not content-based),
 * meaning two uploads targeting the same storage path are treated as duplicates
 * regardless of file content, while identical files stored at different paths
 * are treated as distinct entries.
 *
 * Architecture Role: Utility layer consumed by the upload route in server.js.
 */

'use strict';

const crypto = require('crypto');
const path = require('path');

/**
 * DeduplicationService encapsulates all path-hashing logic for video
 * deduplication. It normalizes file paths to ensure deterministic hash
 * output across platforms (Windows backslashes vs. POSIX forward slashes).
 */
class DeduplicationService {

    /**
     * Normalizes a file path to produce a platform-agnostic, deterministic
     * string suitable for hashing.
     *
     * Steps:
     *   1. Resolve to absolute path (eliminates relative segments like ../).
     *   2. Replace all backslashes with forward slashes (Windows compat).
     *   3. Convert to lowercase (case-insensitive file systems like NTFS).
     *   4. Trim trailing slashes.
     *
     * @param {string} filePath - The raw file path to normalize.
     * @returns {string} The normalized, deterministic path string.
     * @throws {Error} If filePath is falsy or not a string.
     */
    static normalizePath(filePath) {
        if (!filePath || typeof filePath !== 'string') {
            throw new Error('DeduplicationService.normalizePath: filePath must be a non-empty string.');
        }

        let normalized = path.resolve(filePath);

        // Replace Windows backslashes with forward slashes for cross-platform consistency
        normalized = normalized.replace(/\\/g, '/');

        // Lowercase for case-insensitive filesystems (Windows NTFS)
        normalized = normalized.toLowerCase();

        // Remove trailing slash if present (unless root path)
        if (normalized.length > 1 && normalized.endsWith('/')) {
            normalized = normalized.slice(0, -1);
        }

        return normalized;
    }

    /**
     * Calculates a SHA-256 hash of the normalized file path.
     *
     * This is the primary deduplication function. It produces a deterministic
     * hex digest from the file's storage path, enabling fast O(1) DB lookups
     * for duplicate detection without reading the file content.
     *
     * @param {string} filePath - The file path to hash.
     * @returns {string} A 64-character lowercase hex string (SHA-256 digest).
     * @throws {Error} If filePath is falsy or not a string.
     */
    static calculatePathHash(filePath) {
        const normalized = DeduplicationService.normalizePath(filePath);

        const hash = crypto
            .createHash('sha256')
            .update(normalized, 'utf8')
            .digest('hex');

        return hash;
    }
}

module.exports = DeduplicationService;