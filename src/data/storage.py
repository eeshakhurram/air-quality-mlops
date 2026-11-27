"""
OBJECT STORAGE (S3-compatible) used to hand validated data from Airflow to Kubeflow.

Default target: the DagsHub repository bucket (free, S3-compatible), built from
DAGSHUB_USERNAME / DAGSHUB_REPO / DAGSHUB_TOKEN.
To use real AWS S3 later (Student 3), set instead:
    STORAGE_ENDPOINT_URL (leave empty for AWS), STORAGE_BUCKET,
    STORAGE_ACCESS_KEY, STORAGE_SECRET_KEY

Run:  python -m src.data.storage upload   --file data/raw/beijing_air_quality_raw.csv --key raw/test.csv
      python -m src.data.storage download --key raw/test.csv --file C:/temp/test.csv
      python -m src.data.storage check
"""
import argparse
import os
import sys
from pathlib import Path

import boto3
from botocore.config import Config

from src.utils.config import load_config  # noqa: F401  (loads .env)
from src.utils.logger import get_logger

logger = get_logger("storage")


def storage_settings() -> dict:
    user = os.getenv("DAGSHUB_USERNAME", "")
    repo = os.getenv("DAGSHUB_REPO", "")
    token = os.getenv("DAGSHUB_TOKEN", "")
    endpoint = os.getenv("STORAGE_ENDPOINT_URL",
                         f"https://dagshub.com/api/v1/repo-buckets/s3/{user}" if user else "")
    settings = {
        "endpoint_url": endpoint or None,
        "bucket": os.getenv("STORAGE_BUCKET", repo),
        "access_key": os.getenv("STORAGE_ACCESS_KEY", token),
        "secret_key": os.getenv("STORAGE_SECRET_KEY", token),
    }
    missing = [k for k in ("bucket", "access_key", "secret_key") if not settings[k]]
    if missing:
        raise RuntimeError(f"Storage not configured, missing: {missing}. "
                           "Set DAGSHUB_USERNAME, DAGSHUB_REPO and DAGSHUB_TOKEN in .env")
    return settings


def get_client():
    s = storage_settings()
    client = boto3.client(
        "s3", endpoint_url=s["endpoint_url"], aws_access_key_id=s["access_key"],
        aws_secret_access_key=s["secret_key"],
        config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 5, "mode": "standard"}),
    )
    return client, s["bucket"]


def upload_file(local_path: str | Path, key: str) -> str:
    client, bucket = get_client()
    client.upload_file(str(local_path), bucket, key)
    uri = f"s3://{bucket}/{key}"
    logger.info("Uploaded %s -> %s", local_path, uri)
    return uri


def download_file(key: str, local_path: str | Path) -> Path:
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    client, bucket = get_client()
    client.download_file(bucket, key, str(local_path))
    logger.info("Downloaded s3://%s/%s -> %s (%.1f MB)", bucket, key, local_path, local_path.stat().st_size / 1e6)
    return local_path


def check_connection() -> bool:
    client, bucket = get_client()
    resp = client.list_objects_v2(Bucket=bucket, MaxKeys=5)
    keys = [o["Key"] for o in resp.get("Contents", [])]
    logger.info("Storage OK: bucket '%s' reachable, first objects: %s", bucket, keys or "(empty)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload/download files to S3-compatible storage")
    parser.add_argument("action", choices=["upload", "download", "check"])
    parser.add_argument("--file", help="local file path")
    parser.add_argument("--key", help="object key inside the bucket, e.g. raw/2017-02-28/data.csv")
    args = parser.parse_args()
    try:
        if args.action == "check":
            check_connection()
        elif args.action == "upload":
            upload_file(args.file, args.key)
        else:
            download_file(args.key, args.file)
        return 0
    except Exception as exc:
        logger.error("STORAGE %s FAILED: %s", args.action.upper(), exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
