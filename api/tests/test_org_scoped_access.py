"""Organization-shared workflows and atomic embed-token usage reservation."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from api.db.models import EmbedTokenModel, OrganizationModel, UserModel

GRAPH = {
    "nodes": [
        {"id": "1", "type": "startCall", "data": {"name": "Start", "prompt": "Hi"}},
        {"id": "2", "type": "endCall", "data": {"name": "End", "prompt": "Bye"}},
    ],
    "edges": [{"id": "e1", "source": "1", "target": "2", "data": {"label": "End"}}],
}


@pytest.fixture
async def two_orgs(async_session, db_session):
    org = OrganizationModel(provider_id="org-scope-a")
    other_org = OrganizationModel(provider_id="org-scope-b")
    async_session.add_all([org, other_org])
    await async_session.flush()

    creator = UserModel(
        provider_id="org-scope-creator", selected_organization_id=org.id
    )
    teammate = UserModel(
        provider_id="org-scope-teammate", selected_organization_id=org.id
    )
    outsider = UserModel(
        provider_id="org-scope-outsider", selected_organization_id=other_org.id
    )
    async_session.add_all([creator, teammate, outsider])
    await async_session.flush()

    workflow = await db_session.create_workflow(
        name="Shared",
        workflow_definition=GRAPH,
        user_id=creator.id,
        organization_id=org.id,
    )
    return SimpleNamespace(
        org=org,
        other_org=other_org,
        creator=creator,
        teammate=teammate,
        outsider=outsider,
        workflow=workflow,
    )


class TestSharedWorkflowRuns:
    async def test_teammate_can_create_run_for_org_workflow(self, db_session, two_orgs):
        run = await db_session.create_workflow_run(
            name="WR-TEXT",
            workflow_id=two_orgs.workflow.id,
            mode="textchat",
            user_id=two_orgs.teammate.id,
            organization_id=two_orgs.org.id,
        )
        assert run.workflow_id == two_orgs.workflow.id

    async def test_other_org_cannot_create_run(self, db_session, two_orgs):
        with pytest.raises(ValueError):
            await db_session.create_workflow_run(
                name="WR-TEXT",
                workflow_id=two_orgs.workflow.id,
                mode="textchat",
                user_id=two_orgs.outsider.id,
                organization_id=two_orgs.other_org.id,
            )

    async def test_without_org_context_stays_creator_scoped(self, db_session, two_orgs):
        with pytest.raises(ValueError):
            await db_session.create_workflow_run(
                name="WR-LEGACY",
                workflow_id=two_orgs.workflow.id,
                mode="textchat",
                user_id=two_orgs.teammate.id,
            )

    async def test_campaign_workflow_name_lookup_is_org_scoped(
        self, db_session, two_orgs
    ):
        from api.routes import campaign as campaign_routes

        db_session.get_campaign = AsyncMock(
            return_value=SimpleNamespace(
                id=1, workflow_id=two_orgs.workflow.id, telephony_configuration_id=None
            )
        )
        build = MagicMock(return_value="response")
        with (
            patch.object(campaign_routes, "_build_campaign_response", build),
            patch.object(
                campaign_routes, "_get_telephony_configuration_name", AsyncMock()
            ),
            patch.object(
                campaign_routes,
                "_get_campaign_stats",
                AsyncMock(return_value=(0, 0)),
            ),
        ):
            try:
                await campaign_routes.get_campaign(1, user=two_orgs.teammate)
            finally:
                del db_session.get_campaign

        assert build.call_args.args[1] == "Shared"


class TestEmbedUsageReservation:
    async def _token(self, async_session, two_orgs, usage_limit):
        token = EmbedTokenModel(
            token=f"emb_test_{usage_limit}",
            workflow_id=two_orgs.workflow.id,
            organization_id=two_orgs.org.id,
            created_by=two_orgs.creator.id,
            usage_limit=usage_limit,
            usage_count=0,
            is_active=True,
        )
        async_session.add(token)
        await async_session.flush()
        return token

    async def test_reservation_stops_at_limit(
        self, db_session, async_session, two_orgs
    ):
        token = await self._token(async_session, two_orgs, usage_limit=2)

        results = [
            await db_session.reserve_embed_token_usage(token.id) for _ in range(3)
        ]

        assert results == [True, True, False]
        await async_session.refresh(token)
        assert token.usage_count == 2

    async def test_release_returns_a_use(self, db_session, async_session, two_orgs):
        token = await self._token(async_session, two_orgs, usage_limit=1)

        assert await db_session.reserve_embed_token_usage(token.id)
        await db_session.release_embed_token_usage(token.id)
        assert await db_session.reserve_embed_token_usage(token.id)

    async def test_unlimited_token_always_reserves(
        self, db_session, async_session, two_orgs
    ):
        token = await self._token(async_session, two_orgs, usage_limit=None)
        assert await db_session.reserve_embed_token_usage(token.id)


class TestEmbedInitRollback:
    def _request(self):
        return SimpleNamespace(
            headers={"origin": "https://site.example.com", "user-agent": "ua"},
            client=SimpleNamespace(host="1.2.3.4"),
        )

    def _db(self, *, reserved=True):
        db = MagicMock()
        db.get_embed_token_by_token = AsyncMock(
            return_value=SimpleNamespace(
                id=7,
                is_active=True,
                expires_at=None,
                usage_limit=1,
                usage_count=0,
                allowed_domains=[],
                workflow_id=3,
                created_by=4,
                organization_id=5,
                settings={},
            )
        )
        db.reserve_embed_token_usage = AsyncMock(return_value=reserved)
        db.release_embed_token_usage = AsyncMock()
        db.create_workflow_run = AsyncMock(return_value=SimpleNamespace(id=99))
        db.delete_workflow_run = AsyncMock()
        db.create_embed_session = AsyncMock()
        return db

    async def _init(self, db):
        from api.routes import public_embed

        with patch.object(public_embed, "db_client", db):
            return await public_embed.initialize_embed_session(
                self._request(), public_embed.InitEmbedRequest(token="emb_x")
            )

    async def test_limit_exhausted_creates_nothing(self):
        db = self._db(reserved=False)

        with pytest.raises(HTTPException) as exc:
            await self._init(db)

        assert exc.value.status_code == 403
        db.create_workflow_run.assert_not_called()

    async def test_session_failure_deletes_run_and_releases_use(self):
        db = self._db()
        db.create_embed_session.side_effect = RuntimeError("db down")

        with pytest.raises(HTTPException):
            await self._init(db)

        db.delete_workflow_run.assert_awaited_once_with(99)
        db.release_embed_token_usage.assert_awaited_once_with(7)

    async def test_run_failure_releases_use(self):
        db = self._db()
        db.create_workflow_run.side_effect = ValueError("missing")

        with pytest.raises(HTTPException):
            await self._init(db)

        db.delete_workflow_run.assert_not_called()
        db.release_embed_token_usage.assert_awaited_once_with(7)

    async def test_success_keeps_reservation_and_uses_token_org(self):
        db = self._db()

        response = await self._init(db)

        assert response.workflow_run_id == 99
        db.release_embed_token_usage.assert_not_called()
        assert db.create_workflow_run.await_args.kwargs["organization_id"] == 5
