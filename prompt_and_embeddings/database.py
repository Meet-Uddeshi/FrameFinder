import os
import psycopg2
from dotenv import load_dotenv
from pgvector.psycopg2 import register_vector
from contextlib import contextmanager

# Load credentials from .env
load_dotenv()

def get_db_connection():
    """Establishes a connection to the PostgreSQL database."""
    try:
        conn = psycopg2.connect(
            host=os.getenv("POSTGRES_HOST", "localhost"),
            port=os.getenv("POSTGRES_PORT", "5432"),
            dbname=os.getenv("POSTGRES_DB", "video_db"),
            user=os.getenv("POSTGRES_USER", "admin"),
            password=os.getenv("POSTGRES_PASSWORD", "password")
        )
        register_vector(conn)
        return conn
    except Exception as e:
        print(f"Error connecting to database: {e}")
        raise

def search_similar_segments(query_vector, limit=5):
    """
    Performs a vector similarity search against the video_segments table.
    """
    conn = None
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        # NOTE: Using temporial_embedding (InternVideo video features) for text alignment.
        # spatial_embedding (2304d) is visually fused but requires aligned text encoder which we lack.
        query = """
            SELECT 
                v.file_path, 
                s.start_time_ms, 
                s.end_time_ms, 
                s.metadata->>'temporial_label' as action,
                (1 - (s.temporial_embedding <=> %s)) as similarity_score
            FROM video_segments s
            JOIN videos v ON s.video_id = v.id
            ORDER BY similarity_score DESC
            LIMIT %s;
        """
        
        # pgvector handles list -> vector casting via register_vector
        cur.execute(query, (query_vector, limit))
        results = cur.fetchall()
        
        formatted_results = []
        for row in results:
            formatted_results.append({
                'file_path': row[0],
                'start_time': row[1],
                'end_time': row[2],
                'action': row[3],
                'score': float(row[4])
            })
            
        return formatted_results

    except Exception as e:
        print(f"Database search failed: {e}")
        return []
    finally:
        if conn:
            conn.close()