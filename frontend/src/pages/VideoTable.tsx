import { useState, useEffect, useCallback, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import {
    Plus,
    Trash2,
    MessageSquare,
    RefreshCw,
    Loader2,
    Video,
    AlertCircle,
    Clock,
    CheckCircle,
    XCircle,
} from 'lucide-react';
import axios from 'axios';

/**
 * Video record as returned by GET /api/videos.
 * Includes chunk-level progress fields for the processing pipeline.
 */
interface VideoRecord {
    id: string;
    file_hash: string;
    file_path: string;
    status: string;
    created_at: string;
    total_chunks: number;
    completed_chunks: number;
}

const BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:3000';

/**
 * Polling intervals (milliseconds).
 * Uses a faster cadence when any video is actively processing.
 */
const POLL_IDLE_MS = 10_000;
const POLL_ACTIVE_MS = 3_000;

/**
 * Returns a human-readable relative time string from an ISO date.
 */
function timeAgo(dateStr: string): string {
    const now = Date.now();
    const then = new Date(dateStr).getTime();
    const diffSec = Math.floor((now - then) / 1000);

    if (diffSec < 60) return `${diffSec}s ago`;
    const diffMin = Math.floor(diffSec / 60);
    if (diffMin < 60) return `${diffMin}m ago`;
    const diffHr = Math.floor(diffMin / 60);
    if (diffHr < 24) return `${diffHr}h ago`;
    const diffDay = Math.floor(diffHr / 24);
    return `${diffDay}d ago`;
}

/**
 * Extracts the filename from a full system file path.
 */
function extractFilename(filePath: string): string {
    const parts = filePath.replace(/\\/g, '/').split('/');
    return parts[parts.length - 1] || filePath;
}

/**
 * StatusBadge renders a color-coded processing status indicator.
 * Completed videos get a subtle glow animation on first appearance.
 */
function StatusBadge({ status }: { status: string }) {
    const upper = status.toUpperCase();

    const config: Record<string, { bg: string; text: string; icon: React.ReactNode; pulse?: boolean }> = {
        PENDING: {
            bg: 'bg-amber-500/15 border-amber-500/30',
            text: 'text-amber-400',
            icon: <Clock className="w-3 h-3" />,
        },
        PROCESSING: {
            bg: 'bg-blue-500/15 border-blue-500/30',
            text: 'text-blue-400',
            icon: <Loader2 className="w-3 h-3 animate-spin" />,
            pulse: true,
        },
        COMPLETED: {
            bg: 'bg-emerald-500/15 border-emerald-500/30',
            text: 'text-emerald-400',
            icon: <CheckCircle className="w-3 h-3" />,
        },
        FAILED: {
            bg: 'bg-red-500/15 border-red-500/30',
            text: 'text-red-400',
            icon: <XCircle className="w-3 h-3" />,
        },
    };

    const c = config[upper] || config['PENDING'];

    return (
        <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-sm text-xs font-mono uppercase tracking-wider border ${c.bg} ${c.text} ${c.pulse ? 'animate-pulse' : ''}`}
        >
            {c.icon}
            {upper}
        </span>
    );
}

/**
 * DeleteConfirmDialog -- inline confirmation before deleting a video.
 */
function DeleteConfirmDialog({
    videoName,
    onConfirm,
    onCancel,
    isDeleting,
}: {
    videoName: string;
    onConfirm: () => void;
    onCancel: () => void;
    isDeleting: boolean;
}) {
    return (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm">
            <Card className="w-full max-w-md">
                <CardHeader>
                    <CardTitle className="text-destructive">Confirm Delete</CardTitle>
                    <CardDescription>This action cannot be undone.</CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                    <p className="text-sm text-muted-foreground">
                        Delete <span className="text-foreground font-medium">{videoName}</span> and all
                        its processed segments and chunks?
                    </p>
                    <div className="flex gap-3 justify-end">
                        <Button variant="outline" size="sm" onClick={onCancel} disabled={isDeleting}>
                            Cancel
                        </Button>
                        <Button variant="destructive" size="sm" onClick={onConfirm} disabled={isDeleting}>
                            {isDeleting ? (
                                <><Loader2 className="w-3 h-3 animate-spin mr-1" /> Deleting...</>
                            ) : (
                                <><Trash2 className="w-3 h-3 mr-1" /> Delete</>
                            )}
                        </Button>
                    </div>
                </CardContent>
            </Card>
        </div>
    );
}

/**
 * VideoTable -- main page component displaying all uploaded videos
 * in a table with live progress bars, status badges, and per-row actions.
 *
 * Adaptive polling: 3s when any video is PENDING/PROCESSING, 10s otherwise.
 */
export const VideoTable = () => {
    const navigate = useNavigate();
    const [videos, setVideos] = useState<VideoRecord[]>([]);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState('');
    const [deleteTarget, setDeleteTarget] = useState<VideoRecord | null>(null);
    const [isDeleting, setIsDeleting] = useState(false);
    const [reprocessingId, setReprocessingId] = useState<string | null>(null);

    // Track previous statuses to detect completed transitions.
    const prevStatusRef = useRef<Record<string, string>>({});

    // IDs that just transitioned to COMPLETED (for highlight animation).
    const [justCompleted, setJustCompleted] = useState<Set<string>>(new Set());

    /**
     * Determines if any video is in an active processing state,
     * used to switch to the faster polling interval.
     */
    const hasActiveProcessing = videos.some(
        (v) => v.status === 'PENDING' || v.status === 'PROCESSING',
    );

    /**
     * Fetch all videos from the backend and detect status transitions.
     */
    const fetchVideos = useCallback(async () => {
        try {
            const res = await axios.get(`${BASE_URL}/api/videos`);
            const newVideos: VideoRecord[] = res.data;

            // Detect videos that just transitioned to COMPLETED.
            const newlyCompleted = new Set<string>();
            for (const v of newVideos) {
                const prev = prevStatusRef.current[v.id];
                if (prev && prev !== 'COMPLETED' && v.status === 'COMPLETED') {
                    newlyCompleted.add(v.id);
                }
                prevStatusRef.current[v.id] = v.status;
            }

            if (newlyCompleted.size > 0) {
                setJustCompleted(newlyCompleted);
                // Clear the highlight animation after 3 seconds.
                setTimeout(() => setJustCompleted(new Set()), 3000);
            }

            setVideos(newVideos);
            setError('');
        } catch (err: any) {
            console.error('Failed to fetch videos:', err);
            setError('Network Error');
        } finally {
            setLoading(false);
        }
    }, []);

    // Adaptive polling: faster when processing, slower when idle.
    useEffect(() => {
        fetchVideos();
        const interval = setInterval(
            fetchVideos,
            hasActiveProcessing ? POLL_ACTIVE_MS : POLL_IDLE_MS,
        );
        return () => clearInterval(interval);
    }, [fetchVideos, hasActiveProcessing]);

    /**
     * Delete a video by ID, then refresh the list.
     */
    const handleDelete = async () => {
        if (!deleteTarget) return;
        setIsDeleting(true);
        try {
            await axios.delete(`${BASE_URL}/api/videos/${deleteTarget.id}`);
            setDeleteTarget(null);
            await fetchVideos();
        } catch (err: any) {
            console.error('Delete failed:', err);
            setError(`Failed to delete video: ${err.message}`);
        } finally {
            setIsDeleting(false);
        }
    };

    /**
     * Reprocess a video: reset and re-enqueue for pipeline processing.
     */
    const handleReprocess = async (videoId: string) => {
        setReprocessingId(videoId);
        try {
            await axios.post(`${BASE_URL}/api/videos/${videoId}/reprocess`);
            await fetchVideos();
        } catch (err: any) {
            console.error('Reprocess failed:', err);
            setError(`Failed to reprocess video: ${err.message}`);
        } finally {
            setReprocessingId(null);
        }
    };

    return (
        <div className="min-h-screen w-full bg-background p-6 font-sans">
            <div className="max-w-6xl mx-auto space-y-6">
                {/* Header */}
                <div className="flex items-center justify-between">
                    <div>
                        <h1 className="text-2xl font-bold tracking-tight text-primary uppercase font-mono">
                            Video Dashboard
                        </h1>
                    </div>
                    <Button onClick={() => navigate('/')} size="default">
                        <Plus className="w-4 h-4" />
                        Add New Video
                    </Button>
                </div>

                {/* Error Banner */}
                {error && (
                    <div className="flex items-center gap-2 text-sm p-3 rounded-sm bg-destructive/10 text-destructive border border-destructive/30 font-mono">
                        <AlertCircle className="w-4 h-4 shrink-0" />
                        <span>{error}</span>
                        <button
                            onClick={() => setError('')}
                            className="ml-auto text-destructive/70 hover:text-destructive text-xs uppercase tracking-wider"
                        >
                            Dismiss
                        </button>
                    </div>
                )}

                {/* Table Card */}
                <Card>
                    <CardHeader>
                        <CardTitle>Uploaded Videos</CardTitle>
                        <CardDescription>Processing status and management actions</CardDescription>
                    </CardHeader>
                    <CardContent>
                        {loading ? (
                            <div className="flex items-center justify-center py-12">
                                <Loader2 className="w-6 h-6 animate-spin text-primary" />
                                <span className="ml-3 text-sm text-muted-foreground font-mono">
                                    Loading videos...
                                </span>
                            </div>
                        ) : videos.length === 0 ? (
                            <div className="flex flex-col items-center justify-center py-16 space-y-4">
                                <Video className="w-12 h-12 text-muted-foreground/50" />
                                <p className="text-sm text-muted-foreground font-mono">
                                    No videos uploaded yet.
                                </p>
                                <Button variant="outline" size="sm" onClick={() => navigate('/')}>
                                    <Plus className="w-3.5 h-3.5" />
                                    Upload your first video
                                </Button>
                            </div>
                        ) : (
                            <div className="overflow-x-auto">
                                <table className="w-full text-sm">
                                    <thead>
                                        <tr className="border-b border-border/30">
                                            <th className="text-left py-3 px-4 text-xs font-mono uppercase tracking-wider text-muted-foreground">
                                                File Name
                                            </th>
                                            <th className="text-left py-3 px-4 text-xs font-mono uppercase tracking-wider text-muted-foreground">
                                                Status
                                            </th>
                                            <th className="text-left py-3 px-4 text-xs font-mono uppercase tracking-wider text-muted-foreground">
                                                Uploaded
                                            </th>
                                            <th className="text-right py-3 px-4 text-xs font-mono uppercase tracking-wider text-muted-foreground">
                                                Actions
                                            </th>
                                        </tr>
                                    </thead>
                                    <tbody>
                                        {videos.map((video) => {
                                            const isProcessing =
                                                video.status === 'PENDING' || video.status === 'PROCESSING';
                                            const isCompleted = video.status === 'COMPLETED';
                                            const wasJustCompleted = justCompleted.has(video.id);

                                            return (
                                                <tr
                                                    key={video.id}
                                                    className={`border-b border-border/10 transition-all duration-500 ${wasJustCompleted
                                                        ? 'bg-emerald-500/10'
                                                        : 'hover:bg-accent/30'
                                                        }`}
                                                >
                                                    <td className="py-3 px-4">
                                                        <div className="flex items-center gap-2">
                                                            <Video className="w-4 h-4 text-muted-foreground shrink-0" />
                                                            <span className="font-mono text-foreground truncate max-w-[240px]">
                                                                {extractFilename(video.file_path)}
                                                            </span>
                                                        </div>
                                                    </td>
                                                    <td className="py-3 px-4">
                                                        <StatusBadge status={video.status} />
                                                    </td>

                                                    <td className="py-3 px-4">
                                                        <span className="text-xs text-muted-foreground font-mono">
                                                            {timeAgo(video.created_at)}
                                                        </span>
                                                    </td>
                                                    <td className="py-3 px-4">
                                                        <div className="flex items-center gap-2 justify-end">
                                                            {/* Reprocess button (visible for FAILED or COMPLETED) */}
                                                            {(video.status === 'FAILED' || isCompleted) && (
                                                                <Button
                                                                    variant="outline"
                                                                    size="sm"
                                                                    onClick={() => handleReprocess(video.id)}
                                                                    disabled={reprocessingId === video.id}
                                                                >
                                                                    {reprocessingId === video.id ? (
                                                                        <Loader2 className="w-3 h-3 animate-spin" />
                                                                    ) : (
                                                                        <RefreshCw className="w-3 h-3" />
                                                                    )}
                                                                    <span className="hidden sm:inline">Reprocess</span>
                                                                </Button>
                                                            )}

                                                            {/* Ask AI button -- only enabled when COMPLETED */}
                                                            {isCompleted && (
                                                                <Button
                                                                    variant="secondary"
                                                                    size="sm"
                                                                    onClick={() =>
                                                                        navigate(`/search/${video.id}`)
                                                                    }
                                                                    className={
                                                                        wasJustCompleted
                                                                            ? 'ring-2 ring-emerald-400/50 animate-pulse'
                                                                            : ''
                                                                    }
                                                                >
                                                                    <MessageSquare className="w-3 h-3" />
                                                                    <span className="hidden sm:inline">Ask AI</span>
                                                                </Button>
                                                            )}

                                                            {/* Delete button */}
                                                            <Button
                                                                variant="destructive"
                                                                size="sm"
                                                                onClick={() => setDeleteTarget(video)}
                                                            >
                                                                <Trash2 className="w-3 h-3" />
                                                                <span className="hidden sm:inline">Delete</span>
                                                            </Button>
                                                        </div>
                                                    </td>
                                                </tr>
                                            );
                                        })}
                                    </tbody>
                                </table>
                            </div>
                        )}
                    </CardContent>
                </Card>
            </div>

            {/* Delete Confirmation Modal */}
            {deleteTarget && (
                <DeleteConfirmDialog
                    videoName={extractFilename(deleteTarget.file_path)}
                    onConfirm={handleDelete}
                    onCancel={() => setDeleteTarget(null)}
                    isDeleting={isDeleting}
                />
            )}
        </div>
    );
};