from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
import sys
import os
import uvicorn

pipeline_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if pipeline_root not in sys.path:
    sys.path.append(pipeline_root)

try:
    from app.core.pipeline import process_video
except ImportError as e:
    print(f"Import Error: {e}")
    # Fallback attempt if running from inside app/
    sys.path.append(os.path.join(pipeline_root, "app"))
    from core.pipeline import process_video

app = FastAPI(title="Headless Video Ingestion Service", version="2.0.0")

class IngestRequest(BaseModel):
    video_id: str
    file_path: str
    chunk_id: str = None
    start_time: float = 0.0
    end_time: float = None

@app.get("/health")
def health_check():
    return {"status": "healthy", "mode": "headless_ingestion"}

@app.post("/ingest/chunk", status_code=202)
async def ingest_chunk(request: IngestRequest, background_tasks: BackgroundTasks):
    """
    Trigger headless ingestion for a video chunk.
    """
    if not os.path.exists(request.file_path):
        raise HTTPException(status_code=404, detail=f"Video file not found at {request.file_path}")
        
    # Run in background to avoid blocking API
    background_tasks.add_task(
        process_video, 
        request.video_id, 
        request.file_path,
        request.start_time,
        request.end_time,
        request.chunk_id,
    )
    
    return {
        "status": "chunk_ingestion_started", 
        "video_id": request.video_id, 
        "chunk_id": request.chunk_id
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
    