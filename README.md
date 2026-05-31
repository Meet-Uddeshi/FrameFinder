# Obj-Detection-Prompt

This project is a two-stream video analysis system designed to ingest videos, generate spatial (OpenCLIP ViT-H-14) and temporial (TimeSformer) embeddings, and index them into a PostgreSQL database using `pgvector`. It supports headless ingestion triggered by an API and processed by a background worker.

## Project Structure

```
Obj-Detection-Prompt/
├── backend/                  # Node.js API & Worker Service
│   ├── migrations/           # Database Schema 
│   ├── src/                  # Application Source Code
│   │   ├── server.js         # API Entry Point (Uploads)
│   │   └── queue_worker.js   # Redis Worker (Executes Pipeline)
│   ├── storage/              # Local File Storage
│   │   ├── raw/              # Uploaded Video Files
│   │   └── frames/           # Extracted Keyframes
│   ├── package.json          # Node.js Dependencies
│   └── .env                  # Backend Configuration
│
├── pipeline/                 # Python Video Analysis Pipeline
│   ├── app/                  
│   │   ├── core/
│   │   │   ├── pipeline.py   # Headless Ingestion Script
│   │   │   ├── embedder.py   # Model Loading (ViT-H-14 & TimeSformer)
│   │   │   ├── video_reader.py
│   │   │   └── ...
│   │   ├── models/           # Local Model Weights (vit_h_14.pt)
│   │   ├── utils/            # Logging and Helpers
│   │   └── main.py           # Optional FastAPI Wrapper (Headless Service)
│   ├── scripts/              # Helper Scripts (Migration, Download)
│   └── requirements.txt      # Python Dependencies
│
├── infra/                    # Infrastructure Data (Bind Mounts)
│   ├── data/
│   │   ├── postgres/         # Persistent DB Data
│   │   └── redis/            # Persistent Cache Data
│
├── docker-compose.yml        # Infrastructure Orchestration (DB + Redis)
└── README.md                 # Project Documentation
```

## Setup & usage

### 1. Prerequisites
- Docker & Docker Compose
- Node.js (v18+)
- Python (v3.10+) with `uv` or `pip`

### 2. Infrastructure
Start the database (PostgreSQL + pgvector) and Redis queue:
```bash
docker-compose up -d
```
*Note: This uses local bind mounts in `./infra/data/` for persistence.*

### 3. Backend (API & Worker)
Install dependencies and start the services:
```bash
cd backend
npm install
# Start API Server (Terminal 1)
npm start
# Start Queue Worker (Terminal 2)
npm run worker
```
The API listens on port `3000`.

### 4. Pipeline (Python)
Ensure Python dependencies are installed:
```bash
cd pipeline
pip install -r requirements.txt
# Ensure models are downloaded/placed in app/models/
```

### 5. Running the System
Upload a video to trigger the ingestion process:
```bash
curl -X POST -F "video=@path/to/video.mp4" http://localhost:3000/api/upload
```
- **API**: Receives file -> Storage -> Enqueues Job.
- **Worker**: Dequeues Job -> Runs `pipeline.py`.
- **Pipeline**: Process Video -> Generates Embeddings -> Saves to DB.

### 6. Checking Results
- **Status API**: `GET http://localhost:3000/api/videos/:id`
- **Database**: Connect to `localhost:5432` (User: `admin`, DB: `video_db`) and query `video_segments`.
