"""The provider media WebSocket requires a server-issued capability token."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from api.enums import WorkflowRunState
from api.routes import telephony as telephony_routes
from api.services.telephony.ws_auth import (
    telephony_ws_token,
    telephony_ws_url,
    verify_telephony_ws_token,
)


class TestToken:
    def test_token_round_trips(self):
        token = telephony_ws_token(1, 2, 3)
        assert verify_telephony_ws_token(1, 2, 3, token)

    @pytest.mark.parametrize("ids", [(9, 2, 3), (1, 9, 3), (1, 2, 9)])
    def test_token_is_bound_to_exact_ids(self, ids):
        assert not verify_telephony_ws_token(*ids, telephony_ws_token(1, 2, 3))

    @pytest.mark.parametrize("token", [None, "", "deadbeef"])
    def test_missing_or_forged_token_fails(self, token):
        assert not verify_telephony_ws_token(1, 2, 3, token)

    def test_url_carries_token_as_path_segment(self):
        url = telephony_ws_url("wss://api.example.com", 1, 2, 3)
        assert url == (
            "wss://api.example.com/api/v1/telephony/ws/1/2/3/"
            f"{telephony_ws_token(1, 2, 3)}"
        )
        assert "?" not in url  # Twilio Media Streams reject query strings


class TestWebsocketEndpoints:
    async def test_invalid_token_is_closed_before_accept(self):
        websocket = AsyncMock()
        with patch.object(
            telephony_routes, "_handle_telephony_websocket", new=AsyncMock()
        ) as handler:
            await telephony_routes.websocket_endpoint(websocket, 1, 2, 3, "forged")

        websocket.accept.assert_not_called()
        websocket.close.assert_awaited_once_with(
            code=4401, reason="Invalid media stream token"
        )
        handler.assert_not_called()

    async def test_valid_token_reaches_handler(self):
        websocket = AsyncMock()
        with patch.object(
            telephony_routes, "_handle_telephony_websocket", new=AsyncMock()
        ) as handler:
            await telephony_routes.websocket_endpoint(
                websocket, 1, 2, 3, telephony_ws_token(1, 2, 3)
            )

        websocket.accept.assert_awaited_once()
        handler.assert_awaited_once_with(websocket, 1, 2, 3)

    async def test_legacy_tokenless_path_is_rejected(self):
        websocket = AsyncMock()
        await telephony_routes.legacy_websocket_endpoint(websocket)
        websocket.accept.assert_not_called()
        websocket.close.assert_awaited_once()

    async def test_ari_requires_token(self):
        websocket = AsyncMock()
        websocket.query_params = {
            "workflow_id": "1",
            "user_id": "2",
            "workflow_run_id": "3",
        }
        with patch.object(
            telephony_routes, "_handle_telephony_websocket", new=AsyncMock()
        ) as handler:
            await telephony_routes.websocket_ari_endpoint(websocket)

        websocket.accept.assert_not_called()
        handler.assert_not_called()

        websocket = AsyncMock()
        websocket.query_params = {
            "workflow_id": "1",
            "user_id": "2",
            "workflow_run_id": "3",
            "ws_token": telephony_ws_token(1, 2, 3),
        }
        with patch.object(
            telephony_routes, "_handle_telephony_websocket", new=AsyncMock()
        ) as handler:
            await telephony_routes.websocket_ari_endpoint(websocket)

        websocket.accept.assert_awaited_once_with(subprotocol="media")
        handler.assert_awaited_once_with(websocket, 1, 2, 3)

    async def test_handler_rejects_run_from_another_workflow(self):
        websocket = AsyncMock()
        run = SimpleNamespace(
            id=3,
            workflow_id=999,
            mode="twilio",
            state=WorkflowRunState.INITIALIZED.value,
            initial_context={"provider": "twilio"},
            gathered_context={},
        )
        provider_lookup = AsyncMock()
        with (
            patch.object(telephony_routes, "db_client") as db,
            patch.object(
                telephony_routes, "get_telephony_provider_for_run", new=provider_lookup
            ),
            patch.object(
                telephony_routes, "_release_inbound_slot_for_run", new=AsyncMock()
            ),
        ):
            db.get_workflow_run = AsyncMock(return_value=run)
            db.get_workflow = AsyncMock(
                return_value=SimpleNamespace(id=1, organization_id=5)
            )
            db.update_workflow_run = AsyncMock()
            await telephony_routes._handle_telephony_websocket(websocket, 1, 2, 3)

        websocket.close.assert_awaited_once_with(
            code=4404, reason="Workflow run not found"
        )
        provider_lookup.assert_not_called()
        db.update_workflow_run.assert_not_called()


async def test_twiml_stream_url_includes_token():
    from api.services.telephony.providers.twilio.provider import TwilioProvider

    with patch(
        "api.services.telephony.providers.twilio.provider.get_backend_endpoints",
        new=AsyncMock(
            return_value=("https://api.example.com", "wss://api.example.com")
        ),
    ):
        twiml = await TwilioProvider({"account_sid": "AC1"}).get_webhook_response(
            1, 2, 3
        )

    assert telephony_ws_url("wss://api.example.com", 1, 2, 3) in twiml
