import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '../components/ui/Card';
import { Button } from '../components/ui/Button';

import { Upload, Play, CheckCircle, Loader2, AlertCircle, RefreshCw, ArrowRight } from 'lucide-react';
import axios from 'axios';

const BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:3000';

export const Home = () => {
    const navigate = useNavigate();
    const [file, setFile] = useState<File | null>(null);
    const [status, setStatus] = useState<'idle' | 'uploading' | 'processing' | 'success' | 'error' | 'duplicate'>('idle');
    const [message, setMessage] = useState('');

    // Duplicate-specific state: holds the existing video ID when a duplicate is detected.
    const [duplicateVideoId, setDuplicateVideoId] = useState<string | null>(null);
    const [isReprocessing, setIsReprocessing] = useState(false);

    const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
        if (e.target.files && e.target.files[0]) {
            setFile(e.target.files[0]);
            setStatus('idle');
            setMessage('');
            setDuplicateVideoId(null);
        }
    };

    const handleUpload = async () => {
        if (!file) {
            setStatus('error');
            setMessage('Please select a video file first.');
            return;
        }

        setStatus('uploading');
        setDuplicateVideoId(null);
        const formData = new FormData();
        formData.append('video', file);

        try {
            const response = await axios.post(`${BASE_URL}/api/upload`, formData, {
                headers: {
                    'Content-Type': 'multipart/form-data',
                },
            });

            // Backend returns 200 for duplicates, 202 for new uploads.
            if (response.status === 200 && response.data.message === 'Video already exists') {
                setStatus('duplicate');
                setMessage(
                    `This video has already been uploaded (Status: ${response.data.status}).`,
                );
                setDuplicateVideoId(response.data.video_id);
            } else if (response.status === 202) {
                setStatus('success');
                setMessage(`Video accepted for processing! ID: ${response.data.video_id}`);
                // Auto-navigate to the video dashboard after a brief delay.
                setTimeout(() => navigate('/videos'), 1500);
            } else {
                throw new Error('Unexpected response');
            }
        } catch (error: any) {
            console.error(error);
            setStatus('error');
            setMessage(error.response?.data?.error || error.message || 'Failed to upload video.');
        }
    };

    /**
     * Reprocess a duplicate video: calls the reprocess endpoint and navigates on success.
     */
    const handleReprocess = async () => {
        if (!duplicateVideoId) return;
        setIsReprocessing(true);
        try {
            await axios.post(`${BASE_URL}/api/videos/${duplicateVideoId}/reprocess`);
            setStatus('success');
            setMessage('Video reprocessing started!');
            setDuplicateVideoId(null);
            setTimeout(() => navigate('/videos'), 1500);
        } catch (error: any) {
            console.error(error);
            setMessage(error.response?.data?.error || 'Failed to reprocess video.');
        } finally {
            setIsReprocessing(false);
        }
    };

    return (
        <div className="min-h-screen w-full flex items-center justify-center bg-background p-4 font-sans">
            <Card className="w-full max-w-lg border-border/50 bg-card/50 backdrop-blur-sm shadow-xl">
                <CardHeader className="text-center">
                    <CardTitle className="text-2xl font-bold tracking-tight text-primary">Video Ingestion</CardTitle>
                    <CardDescription>Upload a video to start the preprocessing pipeline.</CardDescription>
                </CardHeader>
                <CardContent className="space-y-6">

                    {/* Upload Area */}
                    <div className="flex flex-col gap-4">
                        <label
                            htmlFor="video-upload"
                            className={`flex flex-col items-center justify-center w-full h-48 border-2 border-dashed rounded-lg cursor-pointer transition-colors
                                ${status === 'error' || status === 'duplicate' ? 'border-destructive/50 bg-destructive/5' : 'border-muted-foreground/25 hover:border-primary/50 hover:bg-primary/5'}
                                ${file && status !== 'error' && status !== 'duplicate' ? 'border-primary/50 bg-primary/5' : ''}
                            `}
                        >
                            <div className="flex flex-col items-center justify-center pt-5 pb-6">
                                {file ? (
                                    <>
                                        <CheckCircle className="w-10 h-10 mb-3 text-primary" />
                                        <p className="mb-2 text-sm text-foreground font-medium">{file.name}</p>
                                        <p className="text-xs text-muted-foreground">{(file.size / (1024 * 1024)).toFixed(2)} MB</p>
                                    </>
                                ) : (
                                    <>
                                        <Upload className="w-10 h-10 mb-3 text-muted-foreground" />
                                        <p className="mb-2 text-sm text-muted-foreground"><span className="font-semibold">Click to upload</span> or drag and drop</p>
                                        <p className="text-xs text-muted-foreground">MP4, AVI, MOV (MAX. 500MB)</p>
                                    </>
                                )}
                            </div>
                            <input id="video-upload" type="file" accept="video/*" className="hidden" onChange={handleFileChange} disabled={status === 'uploading' || status === 'processing'} />
                        </label>
                    </div>

                    {/* Action Button */}
                    <Button
                        className="w-full h-12 text-lg"
                        onClick={handleUpload}
                        disabled={!file || status === 'uploading' || status === 'processing'}
                        variant={status === 'error' ? 'destructive' : 'default'}
                    >
                        {status === 'uploading' ? (
                            <><Loader2 className="mr-2 h-5 w-5 animate-spin" /> Uploading...</>
                        ) : status === 'success' ? (
                            <><CheckCircle className="mr-2 h-5 w-5" /> Done</>
                        ) : (
                            <><Play className="mr-2 h-5 w-5 fill-current" /> Process Video</>
                        )}
                    </Button>

                    {/* Duplicate Detection Banner */}
                    {status === 'duplicate' && (
                        <div className="space-y-3 p-4 rounded-sm bg-destructive/10 border border-destructive/30">
                            <div className="flex items-center gap-2 text-sm text-destructive">
                                <AlertCircle className="w-4 h-4 shrink-0" />
                                <span className="font-mono">{message}</span>
                            </div>
                            <div className="flex gap-2">
                                <Button
                                    variant="destructive"
                                    size="sm"
                                    onClick={handleReprocess}
                                    disabled={isReprocessing}
                                >
                                    {isReprocessing ? (
                                        <><Loader2 className="w-3 h-3 animate-spin mr-1" /> Reprocessing...</>
                                    ) : (
                                        <><RefreshCw className="w-3 h-3 mr-1" /> Reprocess</>
                                    )}
                                </Button>
                                <Button
                                    variant="outline"
                                    size="sm"
                                    onClick={() => navigate('/videos')}
                                >
                                    <ArrowRight className="w-3 h-3 mr-1" /> View Videos
                                </Button>
                            </div>
                        </div>
                    )}

                    {/* Standard Status Message (success / error, not duplicate) */}
                    {message && status !== 'duplicate' && (
                        <div className={`flex items-center justify-center gap-2 text-sm p-3 rounded-md ${status === 'error' ? 'bg-destructive/10 text-destructive' : 'bg-green-500/10 text-green-500'}`}>
                            {status === 'error' && <AlertCircle className="w-4 h-4" />}
                            <span>{message}</span>
                        </div>
                    )}

                    {/* Navigation link to video dashboard */}
                    <div className="text-center">
                        <button
                            onClick={() => navigate('/videos')}
                            className="text-xs text-muted-foreground hover:text-primary transition-colors font-mono uppercase tracking-wider"
                        >
                            View All Videos &rarr;
                        </button>
                    </div>

                </CardContent>
            </Card>
        </div>
    );
};