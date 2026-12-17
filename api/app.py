import os
import uuid
from typing import Any

import boto3
import psycopg
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from redis import Redis
from rq import Queue

DATABASE_URL = os.environ["DATABASE_URL"]
REDIS_URL = os.environ["REDIS_URL"]
S3_ENDPOINT = os.environ["S3_ENDPOINT"]
S3_ACCESS_KEY = os.environ["S3_ACCESS_KEY"]
S3_SECRET_KEY = os.environ["S3_SECRET_KEY"]
S3_BUCKET = os.environ["S3_BUCKET"]

app = FastAPI(title="3D Scan Control Plane API")
redis_conn = Redis.from_url(REDIS_URL)
job_queue = Queue("default", connection=redis_conn)

s3 = boto3.client(
    "s3",
    endpoint_url=S3_ENDPOINT,
    aws_access_key_id=S3_ACCESS_KEY,
    aws_secret_access_key=S3_SECRET_KEY,
)


def init_db() -> None:
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS scans (
                    scan_id TEXT PRIMARY KEY,
                    sku TEXT NOT NULL,
                    rig_metadata JSONB NOT NULL,
                    status TEXT NOT NULL,
                    model_key TEXT,
                    qc_report JSONB
                );
                """
            )
            conn.commit()


def ensure_bucket() -> None:
    existing = [b["Name"] for b in s3.list_buckets().get("Buckets", [])]
    if S3_BUCKET not in existing:
        s3.create_bucket(Bucket=S3_BUCKET)


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    ensure_bucket()


class CreateScanRequest(BaseModel):
    sku: str = Field(..., min_length=1)
    file_count: int = Field(72, ge=1)
    rig_metadata: dict[str, Any] = Field(default_factory=dict)


@app.post("/scans")
def create_scan(payload: CreateScanRequest) -> dict[str, Any]:
    scan_id = f"scan_{uuid.uuid4().hex[:10]}"
    raw_prefix = f"raw/{payload.sku}/{scan_id}"

    upload_urls = []
    for idx in range(payload.file_count):
        object_key = f"{raw_prefix}/img_{idx:04d}.jpg"
        presigned_url = s3.generate_presigned_url(
            ClientMethod="put_object",
            Params={"Bucket": S3_BUCKET, "Key": object_key, "ContentType": "image/jpeg"},
            ExpiresIn=3600,
        )
        upload_urls.append({"index": idx, "key": object_key, "upload_url": presigned_url})

    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO scans (scan_id, sku, rig_metadata, status)
                VALUES (%s, %s, %s::jsonb, %s)
                """,
                (scan_id, payload.sku, psycopg.types.json.Jsonb(payload.rig_metadata), "UPLOADING"),
            )
            conn.commit()

    return {
        "scan_id": scan_id,
        "sku": payload.sku,
        "raw_prefix": raw_prefix,
        "uploads": upload_urls,
    }


@app.post("/scans/{scan_id}/enqueue")
def enqueue_scan(scan_id: str) -> dict[str, str]:
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT sku FROM scans WHERE scan_id = %s", (scan_id,))
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Scan tidak ditemukan")
            sku = row[0]
            cur.execute("UPDATE scans SET status = %s WHERE scan_id = %s", ("QUEUED", scan_id))
            conn.commit()

    rq_job = job_queue.enqueue(
        "pipeline.run_reconstruction_job",
        scan_id,
        sku,
        job_timeout="2h",
        retry_max=2,
    )
    return {"scan_id": scan_id, "job_id": rq_job.id, "status": "QUEUED"}


@app.get("/scans/{scan_id}")
def get_scan(scan_id: str) -> dict[str, Any]:
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT scan_id, sku, rig_metadata, status, model_key, qc_report FROM scans WHERE scan_id = %s",
                (scan_id,),
            )
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Scan tidak ditemukan")
            return {
                "scan_id": row[0],
                "sku": row[1],
                "rig_metadata": row[2],
                "status": row[3],
                "model_key": row[4],
                "qc_report": row[5],
            }