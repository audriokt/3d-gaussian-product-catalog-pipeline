import json
import os
import subprocess
from pathlib import Path
from typing import Any

import boto3

S3_ENDPOINT = os.environ["S3_ENDPOINT"]
S3_ACCESS_KEY = os.environ["S3_ACCESS_KEY"]
S3_SECRET_KEY = os.environ["S3_SECRET_KEY"]
S3_BUCKET = os.environ["S3_BUCKET"]
WORK_ROOT = Path("/work")

s3 = boto3.client(
    "s3",
    endpoint_url=S3_ENDPOINT,
    aws_access_key_id=S3_ACCESS_KEY,
    aws_secret_access_key=S3_SECRET_KEY,
)


def download_raw_images(sku: str, scan_id: str, local_raw_dir: Path) -> list[Path]:
    local_raw_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"raw/{sku}/{scan_id}/"
    paginator = s3.get_paginator("list_objects_v2")
    downloaded: list[Path] = []
    for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            target = local_raw_dir / Path(key).name
            if not target.exists():
                s3.download_file(S3_BUCKET, key, str(target))
            downloaded.append(target)
    return sorted(downloaded)


def step_rembg(raw_dir: Path, out_dir: Path) -> Path:
    done_marker = out_dir / ".done"
    out_dir.mkdir(parents=True, exist_ok=True)
    if done_marker.exists():
        return out_dir
    # Ganti perintah di bawah dengan script rembg aktual Anda
    for img in sorted(raw_dir.glob("*.jpg")):
        (out_dir / img.name).write_bytes(img.read_bytes())
    done_marker.touch()
    return out_dir


def step_colmap(masked_dir: Path, out_dir: Path) -> dict[str, Any]:
    done_marker = out_dir / ".done"
    metrics_file = out_dir / "metrics.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    if done_marker.exists() and metrics_file.exists():
        return json.loads(metrics_file.read_text())

    total_images = len(list(masked_dir.glob("*.jpg")))
    # Di produksi: jalankan COLMAP dan hitung jumlah gambar terkalibrasi
    registered_images = total_images
    ratio = (registered_images / total_images) if total_images else 0.0
    metrics = {
        "total_images": total_images,
        "registered_images": registered_images,
        "registration_ratio": ratio,
    }
    metrics_file.write_text(json.dumps(metrics))
    done_marker.touch()
    return metrics


def step_train_and_export(colmap_dir: Path, out_dir: Path) -> Path:
    done_marker = out_dir / ".done"
    ply_path = out_dir / "splat.ply"
    out_dir.mkdir(parents=True, exist_ok=True)
    if done_marker.exists() and ply_path.exists():
        return ply_path

    # Di produksi: panggil `ns-train splatfacto ...` dan `ns-export gaussian-splat ...`
    # subprocess.run(["ns-train", ...], check=True)
    ply_path.write_text("ply placeholder")
    done_marker.touch()
    return ply_path


def step_clean_and_compress(ply_path: Path, out_dir: Path) -> Path:
    done_marker = out_dir / ".done"
    sog_path = out_dir / "model.sog"
    out_dir.mkdir(parents=True, exist_ok=True)
    if done_marker.exists() and sog_path.exists():
        return sog_path

    # Di produksi: bersihkan splat outlier dan kompres ke .sog / .spz + render poster/360
    sog_path.write_bytes(ply_path.read_bytes())
    done_marker.touch()
    return sog_path


def run_reconstruction_job(scan_id: str, sku: str) -> dict[str, Any]:
    job_dir = WORK_ROOT / sku / scan_id
    raw_dir = job_dir / "01_raw"
    rembg_dir = job_dir / "02_rembg"
    colmap_dir = job_dir / "03_colmap"
    train_dir = job_dir / "04_train"
    compress_dir = job_dir / "05_compress"

    download_raw_images(sku, scan_id, raw_dir)
    masked_dir = step_rembg(raw_dir, rembg_dir)
    colmap_metrics = step_colmap(masked_dir, colmap_dir)

    if colmap_metrics["registration_ratio"] < 0.90:
        qc = {"passed": False, "reason": "Rasio registrasi COLMAP di bawah 90%", **colmap_metrics}
        s3.put_object(
            Bucket=S3_BUCKET,
            Key=f"logs/{sku}/{scan_id}/qc.json",
            Body=json.dumps(qc).encode("utf-8"),
        )
        return qc

    ply_file = step_train_and_export(colmap_dir, train_dir)
    final_model = step_clean_and_compress(ply_file, compress_dir)

    model_key = f"models/{sku}/{scan_id}/model.sog"
    s3.upload_file(str(final_model), S3_BUCKET, model_key)

    qc = {"passed": True, "model_key": model_key, **colmap_metrics}
    s3.put_object(
        Bucket=S3_BUCKET,
        Key=f"logs/{sku}/{scan_id}/qc.json",
        Body=json.dumps(qc).encode("utf-8"),
    )
    return qc