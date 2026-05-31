import { useState, useEffect, useRef, useCallback } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import { Input } from '../components/ui/Input';
import {
    Search,
    ArrowLeft,
    Loader2,
    AlertCircle,
    Clock,
    Sparkles,
    Image as ImageIcon,
} from 'lucide-react';
import axios from 'axios';

/**
 * A single YOLO detection stored in segment metadata.
 */
interface YoloDetection {
    bbox: [number, number, number, number];
    class: string;
    confidence?: number;
}

/**
 * A single search result returned by the API.
 */
interface SearchResult {
    video_id: string;
    start_time_ms: number;
    end_time_ms: number;
    start_time_formatted: string;
    end_time_formatted: string;
    score: number;
    metadata: Record<string, unknown> | null;
    video_name: string;
    frame_base64: string | null;
    frame_width: number;
    frame_height: number;
    center_frame_path: string | null;
}

/**
 * FrameCanvas -- renders a keyframe image on a canvas and overlays YOLO
 * bounding boxes with labels. Boxes whose class matches the search query
 * are drawn in green; all other detected objects are drawn in orange.
 * Border thickness is set to 2.5px for clear visibility without being heavy.
 */
const FrameCanvas = ({
    base64,
    frameWidth,
    frameHeight,
    detections,
    queryKeywords,
}: {
    base64: string;
    frameWidth: number;
    frameHeight: number;
    detections: YoloDetection[];
    queryKeywords: Set<string>;
}) => {
    const canvasRef = useRef<HTMLCanvasElement>(null);

    const draw = useCallback(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        const img = new window.Image();
        img.onload = () => {
            // Match canvas logical size to displayed size to avoid blurry scaling.
            canvas.width = canvas.offsetWidth;
            canvas.height = canvas.offsetHeight;

            ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

            if (!detections.length || !frameWidth || !frameHeight) return;

            // Scale factor from original pixel coords to canvas display size.
            const scaleX = canvas.width / frameWidth;
            const scaleY = canvas.height / frameHeight;

            detections.forEach((det) => {
                const [x1, y1, x2, y2] = det.bbox;
                const sx = x1 * scaleX;
                const sy = y1 * scaleY;
                const sw = (x2 - x1) * scaleX;
                const sh = (y2 - y1) * scaleY;

                // Draw only boxes for detections that match the search query.
                const isMatch = queryKeywords.has(det.class.toLowerCase());
                if (!isMatch) return;

                const color = '#22c55e';

                // Border thickness 2.5px -- medium, clearly visible without being heavy.
                ctx.strokeStyle = color;
                ctx.lineWidth = 2.5;
                ctx.strokeRect(sx, sy, sw, sh);

                // Label background for readability.
                const label = det.confidence
                    ? `${det.class} ${Math.round(det.confidence * 100)}%`
                    : det.class;
                ctx.font = 'bold 11px monospace';
                const textW = ctx.measureText(label).width;
                const labelH = 16;
                const labelY = sy > labelH + 2 ? sy - labelH - 2 : sy + 2;

                ctx.fillStyle = color;
                ctx.fillRect(sx, labelY, textW + 6, labelH);

                ctx.fillStyle = '#000000';
                ctx.fillText(label, sx + 3, labelY + labelH - 3);
            });
        };
        img.src = `data:image/jpeg;base64,${base64}`;
    }, [base64, frameWidth, frameHeight, detections, queryKeywords]);

    useEffect(() => {
        draw();
    }, [draw]);

    return (
        <canvas
            ref={canvasRef}
            className="w-full h-full"
            style={{ display: 'block' }}
        />
    );
};


const BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:3000';

/**
 * Example prompt suggestions shown as clickable chips below the search input.
 * Covers common search scenarios: actions, objects, scenes, and descriptive queries.
 * Clicking a chip fills the input and fires the search immediately.
 */
const EXAMPLE_PROMPTS = [
    'person running',
    'red car',
    'person sitting',
    'crowd walking',
    'person on phone',
    'person with bag',
    'vehicle moving fast',
    'group of people',
    'indoor scene',
    'outdoor scene',
];

/**
 * SearchPage -- allows users to search within a specific video by typing
 * a natural-language query. The query is converted to a CLIP text embedding
 * on the backend and compared against stored video segment embeddings.
 *
 * Results are displayed as cards with the matched keyframe, timestamp range,
 * similarity score, and action label from metadata.
 */
export const SearchPage = () => {
    const { videoId } = useParams<{ videoId: string }>();
    const navigate = useNavigate();

    const [query, setQuery] = useState('');
    const [results, setResults] = useState<SearchResult[]>([]);
    const [loading, setLoading] = useState(false);
    const [loadingMore, setLoadingMore] = useState(false);
    const [error, setError] = useState('');
    const [notFound, setNotFound] = useState(false);
    const [videoName, setVideoName] = useState('');

    const DEFAULT_LIMIT = 5;
    const SHOW_MORE_LIMIT = 20;

    // Fetch video name for the header on mount.
    useEffect(() => {
        if (!videoId) return;
        axios
            .get(`${BASE_URL}/api/videos`)
            .then((res) => {
                const video = res.data.find((v: { id: string }) => v.id === videoId);
                if (video) {
                    const name = video.file_path
                        .replace(/\\/g, '/')
                        .split('/')
                        .pop()
                        ?.replace(/\.[^.]+$/, '') || 'Video';
                    setVideoName(name);
                }
            })
            .catch(() => {
                // Non-critical -- header will just say "Video"
            });
    }, [videoId]);

    /**
     * Submit the search query to the backend proxy. Uses DEFAULT_LIMIT (5) for initial load.
     * Accepts an optional overrideQuery so example prompt chips can pass their text directly,
     * since setQuery() is async and query state may not update before handleSearch fires.
     */
    const handleSearch = async (overrideQuery?: string) => {
        const q = (overrideQuery ?? query).trim();
        if (!q) return;

        if (overrideQuery) setQuery(overrideQuery);
        setLoading(true);
        setError('');
        setNotFound(false);
        setResults([]);

        try {
            const res = await axios.post(`${BASE_URL}/api/search`, {
                query: q,
                video_id: videoId,
                limit: DEFAULT_LIMIT,
            });
            setResults(res.data.results || []);
            if ((res.data.results || []).length === 0) {
                setNotFound(true);
            }
        } catch (err: any) {
            console.error('Search failed:', err);
            setError(
                err.response?.data?.error ||
                'Search service unavailable. Make sure the search service is running on port 8002.',
            );
        } finally {
            setLoading(false);
        }
    };

    /**
     * Request more results (same query, higher limit). Shown when user clicks "Show more".
     */
    const handleShowMore = async () => {
        if (!query.trim()) return;

        setLoadingMore(true);
        setError('');

        try {
            const res = await axios.post(`${BASE_URL}/api/search`, {
                query: query.trim(),
                video_id: videoId,
                limit: SHOW_MORE_LIMIT,
            });
            setResults(res.data.results || []);
        } catch (err: any) {
            console.error('Show more failed:', err);
            setError(
                err.response?.data?.error ||
                'Failed to load more results.',
            );
        } finally {
            setLoadingMore(false);
        }
    };

    /**
     * Allow Enter key to submit the search.
     */
    const handleKeyDown = (e: React.KeyboardEvent) => {
        if (e.key === 'Enter') handleSearch();
    };

    return (
        <div className="min-h-screen w-full bg-background p-6 font-sans">
            <div className="max-w-5xl mx-auto space-y-6">
                {/* Header */}
                <div className="flex items-center gap-4">
                    <Button variant="outline" size="sm" onClick={() => navigate('/videos')}>
                        <ArrowLeft className="w-4 h-4" />
                        Back
                    </Button>
                    <div>
                        <h1 className="text-2xl font-bold tracking-tight text-primary uppercase font-mono">
                            Ask AI
                        </h1>
                        <p className="text-xs text-muted-foreground font-mono mt-0.5">
                            Searching in: {videoName || videoId || 'All Videos'}
                        </p>
                    </div>
                </div>

                {/* Search Input */}
                <Card>
                    <CardContent className="pt-6 space-y-3">
                        <div className="flex gap-3">
                            <div className="relative flex-1">
                                <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
                                <Input
                                    id="search-query-input"
                                    placeholder="Describe what you're looking for..."
                                    value={query}
                                    onChange={(e) => setQuery(e.target.value)}
                                    onKeyDown={handleKeyDown}
                                    className="pl-10"
                                    disabled={loading}
                                />
                            </div>
                            <Button onClick={() => handleSearch()} disabled={loading || !query.trim()}>
                                {loading ? (
                                    <Loader2 className="w-4 h-4 animate-spin" />
                                ) : (
                                    <Sparkles className="w-4 h-4" />
                                )}
                                Search
                            </Button>
                        </div>

                        {/* Example prompt chips -- click to fill and search instantly */}
                        <div className="flex flex-wrap gap-2 pt-1">
                            <span className="text-xs text-muted-foreground font-mono self-center shrink-0">
                                Try:
                            </span>
                            {EXAMPLE_PROMPTS.map((prompt) => (
                                <button
                                    key={prompt}
                                    onClick={() => handleSearch(prompt)}
                                    disabled={loading}
                                    className="text-xs px-2.5 py-1 rounded-sm border border-border bg-muted hover:bg-primary/10 hover:border-primary/50 font-mono text-muted-foreground hover:text-foreground transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
                                >
                                    {prompt}
                                </button>
                            ))}
                        </div>
                    </CardContent>
                </Card>

                {/* Error Banner */}
                {error && (
                    <div className="flex items-center gap-2 text-sm p-3 rounded-sm bg-destructive/10 text-destructive border border-destructive/30 font-mono">
                        <AlertCircle className="w-4 h-4 shrink-0" />
                        <span>{error}</span>
                    </div>
                )}

                {/* Not Found Banner -- shown when search succeeded but returned no results */}
                {notFound && !error && !loading && (
                    <div className="flex items-center gap-2 text-sm p-4 rounded-sm bg-muted border border-border font-mono text-muted-foreground">
                        <Search className="w-4 h-4 shrink-0 text-primary" />
                        <span>
                            <span className="text-foreground font-semibold">"{query}"</span>
                            {' '}was not found in this video. Try a different search term.
                        </span>
                    </div>
                )}

                {/* Loading State */}
                {loading && (
                    <div className="flex items-center justify-center py-12">
                        <Loader2 className="w-6 h-6 animate-spin text-primary" />
                        <span className="ml-3 text-sm text-muted-foreground font-mono">
                            Analyzing embeddings...
                        </span>
                    </div>
                )}

                {/* Results Grid */}
                {results.length > 0 && (
                    <div className="space-y-4">
                        <div className="flex items-center justify-between">
                            <p className="text-xs text-muted-foreground font-mono uppercase tracking-wider">
                                {results.length} result(s) found
                            </p>
                            {results.length === DEFAULT_LIMIT && (
                                <Button
                                    variant="outline"
                                    size="sm"
                                    onClick={handleShowMore}
                                    disabled={loadingMore}
                                >
                                    {loadingMore ? (
                                        <Loader2 className="w-4 h-4 animate-spin" />
                                    ) : (
                                        'Show more'
                                    )}
                                </Button>
                            )}
                        </div>
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                            {results.map((result, idx) => (
                                <Card
                                    key={`${result.video_id}-${result.start_time_ms}-${idx}`}
                                    className="overflow-hidden transition-all duration-300 hover:border-primary/40"
                                >
                                    {/* Frame with YOLO bounding boxes */}
                                    {result.frame_base64 ? (
                                        <div className="aspect-video bg-muted">
                                            <FrameCanvas
                                                base64={result.frame_base64}
                                                frameWidth={result.frame_width}
                                                frameHeight={result.frame_height}
                                                detections={
                                                    (() => {
                                                        const meta = result.metadata as Record<string, unknown> | null;
                                                        if (!meta) return [];
                                                        const raw = meta.detections ?? meta.objects;
                                                        return Array.isArray(raw) ? (raw as YoloDetection[]) : [];
                                                    })()
                                                }
                                                queryKeywords={
                                                    new Set(
                                                        query
                                                            .toLowerCase()
                                                            .split(/\s+/)
                                                            .filter(Boolean)
                                                    )
                                                }
                                            />
                                        </div>
                                    ) : (
                                        <div className="aspect-video bg-muted flex items-center justify-center">
                                            <ImageIcon className="w-10 h-10 text-muted-foreground/30" />
                                        </div>
                                    )}

                                    <CardContent className="pt-4 space-y-2">
                                        {/* Timestamp */}
                                        <div className="flex items-center gap-2 text-sm">
                                            <Clock className="w-3.5 h-3.5 text-primary" />
                                            <span className="font-mono text-foreground">
                                                {result.start_time_formatted} - {result.end_time_formatted}
                                            </span>
                                        </div>

                                        {/* Action label from metadata */}
                                        {result.metadata && ((result.metadata as any).temporial_label ?? (result.metadata as any).label) && (
                                            <p className="text-xs text-muted-foreground font-mono">
                                                Action: {(result.metadata as any).temporial_label ?? (result.metadata as any).label}
                                            </p>
                                        )}

                                        {/* Video name */}
                                        <p className="text-xs text-muted-foreground truncate">
                                            {result.video_name}
                                        </p>
                                    </CardContent>
                                </Card>
                            ))}
                        </div>
                    </div>
                )}
            </div>
        </div>
    );
};