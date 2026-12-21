import mimetypes
from pathlib import Path
from typing import Protocol
from django.conf import settings


class StorageBackend(Protocol):
    def save_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str: ...
    def read_bytes(self, key: str) -> bytes: ...
    def exists(self, key: str) -> bool: ...
    def health_check(self) -> bool: ...


class LocalFilesystemStorage:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        safe = key.lstrip("/").replace("..", "")
        target = (self.root / safe).resolve()
        if not str(target).startswith(str(self.root.resolve())):
            raise ValueError("Invalid storage key")
        return target

    def save_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return key

    def read_bytes(self, key: str) -> bytes:
        return self._resolve(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._resolve(key).exists()

    def health_check(self) -> bool:
        return self.root.exists()


class S3CompatibleStorage:
    def __init__(self):
        import boto3
        from botocore.client import Config

        self.bucket = settings.S3_BUCKET_NAME
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.S3_ENDPOINT_URL,
            aws_access_key_id=settings.S3_ACCESS_KEY,
            aws_secret_access_key=settings.S3_SECRET_KEY,
            region_name=settings.S3_REGION,
            use_ssl=settings.S3_USE_SSL,
            config=Config(s3={"addressing_style": "path"}, signature_version="s3v4"),
        )
        self._bucket_ready = False

    def _ensure_bucket(self):
        if self._bucket_ready:
            return
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except Exception:
            try:
                self.client.create_bucket(Bucket=self.bucket)
            except Exception:
                pass
        self._bucket_ready = True

    def save_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        self._ensure_bucket()
        if not content_type:
            content_type = mimetypes.guess_type(key)[0] or "application/octet-stream"
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)
        return key

    def read_bytes(self, key: str) -> bytes:
        obj = self.client.get_object(Bucket=self.bucket, Key=key)
        return obj["Body"].read()

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception:
            return False

    def health_check(self) -> bool:
        try:
            self._ensure_bucket()
            self.client.head_bucket(Bucket=self.bucket)
            return True
        except Exception:
            return False


_cached = None


def get_storage_backend() -> StorageBackend:
    global _cached
    if settings.STORAGE_BACKEND == "s3":
        if not isinstance(_cached, S3CompatibleStorage):
            _cached = S3CompatibleStorage()
        return _cached
    if not isinstance(_cached, LocalFilesystemStorage):
        _cached = LocalFilesystemStorage(settings.LOCAL_STORAGE_ROOT)
    return _cached
