import asyncio
import json
from datetime import timedelta
from typing import Any, BinaryIO, Dict, Optional
from urllib.parse import urlsplit

from loguru import logger
from minio import Minio
from minio.error import S3Error

from .base import BaseFileSystem


class MinioFileSystem(BaseFileSystem):
    """MinIO implementation of the filesystem interface for OSS users.

    Two endpoints, two different purposes:
    - endpoint (host:port) + secure (bool): used by the MinIO SDK for
      container-to-container calls. The SDK requires these split.
    - public_endpoint (full URL, e.g. "https://example.com"): used verbatim
      when building URLs that browsers will fetch. Required.
    """

    def __init__(
        self,
        endpoint: str = "localhost:9000",
        access_key: str = "minioadmin",
        secret_key: str = "minioadmin",
        bucket_name: str = "voice-audio",
        secure: bool = False,
        public_endpoint: Optional[str] = None,
        allow_anonymous_access: bool = False,
        presign_host: Optional[str] = None,
        region: str = "us-east-1",
    ):
        """
        Args:
            allow_anonymous_access: Local-development escape hatch. When True the
                bucket gets an anonymous read/write/list policy and URLs are
                returned unsigned. When False (default) the bucket is private and
                every browser/internal URL is a short-lived presigned URL.
            presign_host: Host header MinIO will see for browser requests made to
                ``public_endpoint``. Defaults to the public endpoint's host. Set it
                to the internal host (e.g. ``minio:9000``) when the public URL is
                served by a proxy that rewrites Host, such as the Next.js
                ``/<bucket>/*`` rewrite used by the Coolify deployment.
            region: Region used for offline SigV4 presigning (MinIO default).
        """
        if not public_endpoint:
            raise ValueError(
                "MinioFileSystem requires public_endpoint (set MINIO_PUBLIC_ENDPOINT). "
                "Expected a full URL with scheme, e.g. 'http://localhost:9000' or 'https://example.com'."
            )
        if not (
            public_endpoint.startswith("http://")
            or public_endpoint.startswith("https://")
        ):
            raise ValueError(
                f"MINIO_PUBLIC_ENDPOINT must include a scheme (http:// or https://), got: {public_endpoint!r}"
            )

        self.bucket_name = bucket_name
        self.endpoint = endpoint
        self.public_endpoint = public_endpoint.rstrip("/")
        self.secure = secure
        self.access_key = access_key
        self.secret_key = secret_key
        self.allow_anonymous_access = allow_anonymous_access

        # Client for internal operations (uploads, etc.)
        self.client = Minio(
            endpoint, access_key=access_key, secret_key=secret_key, secure=secure
        )

        # Presigning is pure local computation when the region is known, so these
        # clients never open connections. The internal one signs URLs that other
        # containers fetch; the public one signs for the Host header browsers'
        # requests arrive with at MinIO.
        self._internal_presign_client = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
            region=region,
        )
        public_parts = urlsplit(self.public_endpoint)
        self._public_presign_client = Minio(
            presign_host or public_parts.netloc,
            access_key=access_key,
            secret_key=secret_key,
            secure=public_parts.scheme == "https",
            region=region,
        )

        try:
            if not self.client.bucket_exists(self.bucket_name):
                self.client.make_bucket(self.bucket_name)
        except Exception as e:
            logger.debug(f"Bucket setup note: {e}")

        self._apply_bucket_access_policy()

    def _apply_bucket_access_policy(self) -> None:
        """Make the bucket private unless anonymous access was explicitly enabled.

        Earlier releases always installed a public policy, which persists in the
        MinIO data volume. Removing it here closes that exposure on upgrade.
        """
        try:
            if not self.allow_anonymous_access:
                self.client.delete_bucket_policy(self.bucket_name)
                return

            logger.warning(
                "MINIO_ALLOW_ANONYMOUS_ACCESS is enabled: bucket "
                f"'{self.bucket_name}' allows anonymous list/read/write/delete. "
                "Use this only for local development."
            )
            policy = {
                "Version": "2012-10-17",
                "Statement": [
                    {
                        "Effect": "Allow",
                        "Principal": {"AWS": "*"},
                        "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
                        "Resource": [f"arn:aws:s3:::{self.bucket_name}/*"],
                    },
                    {
                        "Effect": "Allow",
                        "Principal": {"AWS": "*"},
                        "Action": ["s3:ListBucket"],
                        "Resource": [f"arn:aws:s3:::{self.bucket_name}"],
                    },
                ],
            }
            self.client.set_bucket_policy(self.bucket_name, json.dumps(policy))
        except Exception as e:
            # No policy to delete, or a restricted environment.
            logger.debug(f"Bucket policy setup note: {e}")

    def _public_url_from_signed(self, signed_url: str) -> str:
        """Serve a URL signed for the public host from ``public_endpoint``."""
        parts = urlsplit(signed_url)
        query = f"?{parts.query}" if parts.query else ""
        return f"{self.public_endpoint}{parts.path}{query}"

    async def acreate_file(self, file_path: str, content: BinaryIO) -> bool:
        try:
            data = await content.read()

            def _put():
                self.client.put_object(
                    self.bucket_name,
                    file_path,
                    data=bytes(data),
                    length=len(data),
                )

            await asyncio.to_thread(_put)
            return True
        except S3Error:
            return False

    async def aupload_file(self, local_path: str, destination_path: str) -> bool:
        try:

            def _fput():
                self.client.fput_object(self.bucket_name, destination_path, local_path)

            await asyncio.to_thread(_fput)
            return True
        except S3Error:
            return False

    async def aget_signed_url(
        self,
        file_path: str,
        expiration: int = 3600,
        force_inline: bool = False,
        use_internal_endpoint: bool = False,
    ) -> Optional[str]:
        try:
            if self.allow_anonymous_access:
                if use_internal_endpoint:
                    protocol = "https" if self.secure else "http"
                    base = f"{protocol}://{self.endpoint}"
                else:
                    base = self.public_endpoint
                return f"{base}/{self.bucket_name}/{file_path}"

            response_headers = None
            if force_inline:
                content_type = None
                if file_path.endswith(".txt"):
                    content_type = "text/plain"
                elif file_path.endswith(".wav"):
                    content_type = "audio/wav"
                elif file_path.endswith(".mp3"):
                    content_type = "audio/mpeg"
                if content_type:
                    response_headers = {
                        "response-content-type": content_type,
                        "response-content-disposition": "inline",
                    }

            expires = timedelta(seconds=expiration)
            if use_internal_endpoint:
                return self._internal_presign_client.presigned_get_object(
                    self.bucket_name,
                    file_path,
                    expires=expires,
                    response_headers=response_headers,
                )
            signed = self._public_presign_client.presigned_get_object(
                self.bucket_name,
                file_path,
                expires=expires,
                response_headers=response_headers,
            )
            return self._public_url_from_signed(signed)
        except Exception as e:
            logger.error(f"Error generating MinIO URL: {e}")
            return None

    async def aget_file_metadata(self, file_path: str) -> Optional[Dict[str, Any]]:
        """Get MinIO object metadata."""
        try:

            def _stat():
                return self.client.stat_object(self.bucket_name, file_path)

            stat = await asyncio.to_thread(_stat)
            return {
                "size": stat.size,
                "created_at": stat.last_modified,
                "modified_at": stat.last_modified,
                "etag": stat.etag.strip('"') if stat.etag else None,
                "content_type": stat.content_type,
                "storage_class": None,  # MinIO doesn't have storage classes like S3
            }
        except S3Error:
            return None

    async def aget_presigned_put_url(
        self,
        file_path: str,
        expiration: int = 900,
        content_type: str = "text/csv",
        max_size: int = 10_485_760,
        content_length: Optional[int] = None,
    ) -> Optional[str]:
        """Generate a URL for direct browser upload.

        With anonymous access enabled (local development only) this is a plain
        unsigned URL. Otherwise it is a SigV4 presigned PUT scoped to this key
        and expiry. MinIO presigned PUTs cannot bind Content-Length, so callers
        must verify the stored object size before using it.
        """
        try:
            if self.allow_anonymous_access:
                return f"{self.public_endpoint}/{self.bucket_name}/{file_path}"

            signed = self._public_presign_client.presigned_put_object(
                self.bucket_name,
                file_path,
                expires=timedelta(seconds=expiration),
            )
            return self._public_url_from_signed(signed)
        except Exception as e:
            logger.error(f"Error generating MinIO upload URL: {e}")
            return None

    async def adownload_file(self, source_path: str, local_path: str) -> bool:
        """Download a file from MinIO to local path."""
        try:

            def _fget():
                self.client.fget_object(self.bucket_name, source_path, local_path)

            await asyncio.to_thread(_fget)
            return True
        except S3Error:
            return False

    async def acopy_file(self, source_path: str, destination_path: str) -> bool:
        """Copy a file within MinIO (server-side copy)."""
        try:
            from minio.commonconfig import CopySource

            def _copy():
                self.client.copy_object(
                    self.bucket_name,
                    destination_path,
                    CopySource(self.bucket_name, source_path),
                )

            await asyncio.to_thread(_copy)
            return True
        except S3Error:
            return False
