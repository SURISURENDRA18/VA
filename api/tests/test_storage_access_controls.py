"""MinIO bucket privacy, presigned URLs, and upload size enforcement."""

import json
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import pytest

from api.services.filesystem.minio import MinioFileSystem
from api.services.filesystem.s3 import S3FileSystem


def _make_minio(**kwargs) -> tuple[MinioFileSystem, MagicMock]:
    internal_client = MagicMock()
    internal_client.bucket_exists.return_value = True
    real_minio = __import__("minio").Minio

    def factory(endpoint, *args, **kw):
        # Only the first (network) client is mocked; presign clients are real
        # and compute signatures offline.
        if "region" in kw:
            return real_minio(endpoint, *args, **kw)
        return internal_client

    with patch("api.services.filesystem.minio.Minio", side_effect=factory):
        fs = MinioFileSystem(
            endpoint="minio:9000",
            access_key="ak",
            secret_key="sk",
            bucket_name="voice-audio",
            public_endpoint=kwargs.pop("public_endpoint", "https://app.example.com"),
            **kwargs,
        )
    return fs, internal_client


class TestMinioBucketPolicy:
    def test_private_by_default_removes_anonymous_policy(self):
        fs, client = _make_minio()

        client.delete_bucket_policy.assert_called_once_with("voice-audio")
        client.set_bucket_policy.assert_not_called()
        assert fs.allow_anonymous_access is False

    def test_anonymous_policy_only_when_explicitly_enabled(self):
        _, client = _make_minio(allow_anonymous_access=True)

        client.delete_bucket_policy.assert_not_called()
        policy = json.loads(client.set_bucket_policy.call_args.args[1])
        actions = {a for stmt in policy["Statement"] for a in stmt["Action"]}
        assert {"s3:GetObject", "s3:PutObject", "s3:ListBucket"} <= actions


class TestMinioPresignedUrls:
    async def test_private_get_url_is_signed_and_public(self):
        fs, _ = _make_minio()

        url = await fs.aget_signed_url("campaigns/1/a.csv", expiration=120)

        parts = urlsplit(url)
        query = parse_qs(parts.query)
        assert f"{parts.scheme}://{parts.netloc}" == "https://app.example.com"
        assert parts.path == "/voice-audio/campaigns/1/a.csv"
        assert query["X-Amz-Expires"] == ["120"]
        assert "X-Amz-Signature" in query

    async def test_internal_get_url_uses_internal_endpoint(self):
        fs, _ = _make_minio()

        url = await fs.aget_signed_url("a.csv", use_internal_endpoint=True)

        assert url.startswith("http://minio:9000/voice-audio/a.csv?")
        assert "X-Amz-Signature=" in url

    async def test_put_url_is_signed(self):
        fs, _ = _make_minio()

        url = await fs.aget_presigned_put_url("knowledge_base/1/u/doc.pdf")

        assert url.startswith("https://app.example.com/voice-audio/knowledge_base/")
        assert "X-Amz-Signature=" in url

    async def test_presign_host_override_signs_for_proxy_host(self):
        from datetime import datetime, timedelta, timezone

        from minio import Minio

        fs, _ = _make_minio(presign_host="minio:9000")
        url = await fs.aget_signed_url("a.wav")
        assert urlsplit(url).netloc == "app.example.com"

        # The signature must be the one MinIO computes for Host=minio:9000,
        # which is what the Next.js rewrite forwards.
        query = parse_qs(urlsplit(url).query)
        request_date = datetime.strptime(
            query["X-Amz-Date"][0], "%Y%m%dT%H%M%SZ"
        ).replace(tzinfo=timezone.utc)
        expected = Minio(
            "minio:9000", "ak", "sk", secure=True, region="us-east-1"
        ).presigned_get_object(
            "voice-audio",
            "a.wav",
            expires=timedelta(seconds=3600),
            request_date=request_date,
        )
        assert (
            parse_qs(urlsplit(expected).query)["X-Amz-Signature"]
            == query["X-Amz-Signature"]
        )

    async def test_anonymous_mode_keeps_unsigned_urls(self):
        fs, _ = _make_minio(allow_anonymous_access=True)

        assert (
            await fs.aget_signed_url("a.wav")
            == "https://app.example.com/voice-audio/a.wav"
        )
        assert (
            await fs.aget_presigned_put_url("a.csv")
            == "https://app.example.com/voice-audio/a.csv"
        )


class TestS3PresignedPut:
    async def test_content_length_is_bound_into_signature(self, monkeypatch):
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
        fs = S3FileSystem("bucket", "us-east-1")

        url = await fs.aget_presigned_put_url(
            "campaigns/1/a.csv", content_length=1234, max_size=10_485_760
        )

        signed_headers = parse_qs(urlsplit(url).query)["X-Amz-SignedHeaders"][0]
        assert "content-length" in signed_headers.split(";")

    async def test_declared_size_over_limit_is_refused(self, monkeypatch):
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
        fs = S3FileSystem("bucket", "us-east-1")

        with pytest.raises(ValueError):
            await fs.aget_presigned_put_url("a.csv", content_length=11, max_size=10)


class TestUploadedObjectSize:
    async def test_rejects_oversized_object(self):
        fs, client = _make_minio()
        client.stat_object.return_value = MagicMock(
            size=11, last_modified=None, etag=None, content_type=None
        )

        with pytest.raises(ValueError, match="exceeds"):
            await fs.aensure_object_size_within("a.csv", 10)

    async def test_rejects_missing_object(self):
        from minio.error import S3Error

        fs, client = _make_minio()
        client.stat_object.side_effect = S3Error(
            "NoSuchKey", "missing", "a.csv", "r", "h", None
        )

        with pytest.raises(ValueError, match="not found"):
            await fs.aensure_object_size_within("a.csv", 10)

    async def test_accepts_object_within_limit(self):
        fs, client = _make_minio()
        client.stat_object.return_value = MagicMock(
            size=10, last_modified=None, etag=None, content_type=None
        )

        assert await fs.aensure_object_size_within("a.csv", 10) == 10
