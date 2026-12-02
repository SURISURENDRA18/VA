"""Client-supplied storage keys must belong to the caller's organization/run."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from api.schemas.knowledge_base import (
    ProcessDocumentRequestSchema,
    ensure_knowledge_base_key,
)
from api.services.campaign.sources.csv import (
    CSVSyncService,
    ensure_csv_key_in_organization,
)

DOC_UUID = "0b9c6c8e-58e6-4d9d-9f0b-1b7f3f0a2c11"
OTHER_UUID = "7d2f1a40-9d2b-4c8e-b1a2-5e6f7a8b9c0d"


def _user(org_id=1, superuser=False):
    return SimpleNamespace(
        id=10,
        provider_id="p",
        selected_organization_id=org_id,
        is_superuser=superuser,
    )


# ---------------------------------------------------------------------------
# Knowledge base
# ---------------------------------------------------------------------------


class TestKnowledgeBaseKey:
    def test_accepts_issued_key(self):
        key = f"knowledge_base/1/{DOC_UUID}/notes.pdf"
        assert ensure_knowledge_base_key(key, 1, DOC_UUID) == "notes.pdf"

    @pytest.mark.parametrize(
        "key",
        [
            f"knowledge_base/2/{DOC_UUID}/notes.pdf",  # other org
            f"knowledge_base/1/{OTHER_UUID}/notes.pdf",  # other document
            f"knowledge_base/1/{DOC_UUID}/../2/x.pdf",  # extra segments
            f"campaigns/1/{DOC_UUID}/notes.pdf",  # other prefix
            "knowledge_base/1/not-a-uuid/notes.pdf",
            f"knowledge_base/1/{DOC_UUID}/",
        ],
    )
    def test_rejects_foreign_or_malformed_keys(self, key):
        with pytest.raises(ValueError):
            ensure_knowledge_base_key(key, 1, DOC_UUID)


class TestProcessDocumentRoute:
    async def _call(self, s3_key, size=100):
        from api.routes import knowledge_base as kb

        storage = MagicMock()
        storage.aget_file_metadata = AsyncMock(return_value={"size": size})
        storage.aensure_object_size_within = lambda k, m: _real_size_check(
            storage, k, m
        )
        db = MagicMock()
        db.create_document = AsyncMock()
        enqueue = AsyncMock()
        with (
            patch.object(kb, "db_client", db),
            patch.object(kb, "storage_fs", storage),
            patch.object(kb, "enqueue_job", enqueue),
            patch.object(kb, "capture_event"),
        ):
            request = ProcessDocumentRequestSchema(
                document_uuid=DOC_UUID, s3_key=s3_key
            )
            try:
                return await kb.process_document(request, user=_user(org_id=1))
            finally:
                self.db, self.enqueue = db, enqueue

    async def test_foreign_org_key_is_rejected_before_record_or_job(self):
        with pytest.raises(HTTPException) as exc:
            await self._call(f"knowledge_base/2/{DOC_UUID}/secret.pdf")

        assert exc.value.status_code == 403
        self.db.create_document.assert_not_called()
        self.enqueue.assert_not_called()

    async def test_oversized_upload_is_rejected(self):
        with pytest.raises(HTTPException) as exc:
            await self._call(
                f"knowledge_base/1/{DOC_UUID}/big.pdf", size=25 * 1024 * 1024 + 1
            )

        assert exc.value.status_code == 400
        self.db.create_document.assert_not_called()
        self.enqueue.assert_not_called()


async def _real_size_check(storage, key, limit):
    from api.services.filesystem.base import BaseFileSystem

    storage.aget_object_size = lambda k: BaseFileSystem.aget_object_size(storage, k)
    return await BaseFileSystem.aensure_object_size_within(storage, key, limit)


class TestKnowledgeBaseTask:
    async def test_task_refuses_key_outside_document_org(self):
        from api.tasks import knowledge_base_processing as task

        db = MagicMock()
        db.update_document_status = AsyncMock()
        db.get_document_by_id = AsyncMock(
            return_value=SimpleNamespace(organization_id=1, document_uuid=DOC_UUID)
        )
        storage = MagicMock()
        storage.adownload_file = AsyncMock()
        with (
            patch.object(task, "db_client", db),
            patch.object(task, "storage_fs", storage),
        ):
            with pytest.raises(ValueError, match="organization"):
                await task.process_knowledge_base_document(
                    {}, 5, f"knowledge_base/2/{DOC_UUID}/x.pdf", 1, "p"
                )

        storage.adownload_file.assert_not_called()
        assert db.update_document_status.await_args_list[-1].args[1] == "failed"


# ---------------------------------------------------------------------------
# Campaign CSV
# ---------------------------------------------------------------------------


class TestCampaignCsvKey:
    def test_accepts_own_org_key(self):
        ensure_csv_key_in_organization("campaigns/1/abc_list.csv", 1)

    @pytest.mark.parametrize(
        "key,org",
        [
            ("campaigns/2/abc_list.csv", 1),
            ("campaigns/1/../2/abc_list.csv", 1),
            ("campaigns/1/", 1),
            ("knowledge_base/1/abc.csv", 1),
            ("campaigns/1/abc.csv", None),
        ],
    )
    def test_rejects_foreign_keys(self, key, org):
        with pytest.raises(ValueError):
            ensure_csv_key_in_organization(key, org)

    async def test_validate_source_never_reads_foreign_key(self):
        from api.services.campaign.sources import csv as csv_module

        storage = MagicMock()
        storage.aensure_object_size_within = AsyncMock()
        storage.aget_signed_url = AsyncMock()
        with patch.object(csv_module, "storage_fs", storage):
            result = await CSVSyncService().validate_source(
                "campaigns/2/abc_list.csv", organization_id=1
            )

        assert result.is_valid is False
        storage.aensure_object_size_within.assert_not_called()
        storage.aget_signed_url.assert_not_called()

    async def test_validate_source_rejects_oversized_csv(self):
        from api.services.campaign.sources import csv as csv_module

        storage = MagicMock()
        storage.aget_file_metadata = AsyncMock(
            return_value={"size": csv_module.MAX_CAMPAIGN_CSV_BYTES + 1}
        )
        storage.aensure_object_size_within = lambda k, m: _real_size_check(
            storage, k, m
        )
        storage.aget_signed_url = AsyncMock()
        with patch.object(csv_module, "storage_fs", storage):
            result = await CSVSyncService().validate_source(
                "campaigns/1/abc_list.csv", organization_id=1
            )

        assert result.is_valid is False
        assert "exceeds" in result.error.message
        storage.aget_signed_url.assert_not_called()

    async def test_create_campaign_rejects_foreign_key_first(self):
        from api.routes import campaign as campaign_routes

        db = MagicMock()
        db.get_workflow_name = AsyncMock(return_value="wf")
        db.create_campaign = AsyncMock()
        sync = MagicMock()
        sync.validate_source = AsyncMock()
        request = campaign_routes.CreateCampaignRequest(
            name="c",
            workflow_id=3,
            source_type="csv",
            source_id="campaigns/2/abc_list.csv",
        )
        with (
            patch.object(campaign_routes, "db_client", db),
            patch.object(campaign_routes, "get_sync_service", return_value=sync),
        ):
            with pytest.raises(HTTPException) as exc:
                await campaign_routes.create_campaign(request, user=_user(org_id=1))

        assert exc.value.status_code == 403
        sync.validate_source.assert_not_called()
        db.create_campaign.assert_not_called()


# ---------------------------------------------------------------------------
# Voicemail metadata
# ---------------------------------------------------------------------------


class TestVoicemailMetadata:
    async def test_voicemail_key_for_foreign_run_is_denied(self):
        from api.routes import s3_signed_url

        db = MagicMock()
        db.get_workflow_run = AsyncMock(return_value=None)  # not in caller's org
        storage = MagicMock()
        storage.aget_file_metadata = AsyncMock()
        with (
            patch.object(s3_signed_url, "db_client", db),
            patch.object(s3_signed_url, "storage_fs", storage),
        ):
            with pytest.raises(HTTPException) as exc:
                await s3_signed_url.get_file_metadata(
                    key="voicemail_detections/77/clip.wav", user=_user(org_id=1)
                )

        assert exc.value.status_code == 403
        db.get_workflow_run.assert_awaited_once_with(77, organization_id=1)
        storage.aget_file_metadata.assert_not_called()

    async def test_voicemail_key_without_run_id_is_rejected(self):
        from api.routes import s3_signed_url

        with pytest.raises(HTTPException) as exc:
            await s3_signed_url.get_file_metadata(
                key="voicemail_detections/clip.wav", user=_user(org_id=1)
            )

        assert exc.value.status_code == 400

    async def test_voicemail_key_for_own_run_is_allowed(self):
        from api.routes import s3_signed_url

        db = MagicMock()
        db.get_workflow_run = AsyncMock(
            return_value=SimpleNamespace(storage_backend=None)
        )
        storage = MagicMock()
        storage.aget_file_metadata = AsyncMock(return_value={"size": 3})
        with (
            patch.object(s3_signed_url, "db_client", db),
            patch.object(s3_signed_url, "storage_fs", storage),
        ):
            result = await s3_signed_url.get_file_metadata(
                key="voicemail_detections/77/clip.wav", user=_user(org_id=1)
            )

        assert result["metadata"] == {"size": 3}
