import hashlib
import hmac
import time

import pytest

from api.services.telephony.providers.vobiz.provider import VobizProvider


def _provider() -> VobizProvider:
    return VobizProvider(
        {
            "auth_id": "MA_TEST",
            "auth_token": "test-auth-token",
            "application_id": "APP_TEST",
            "from_numbers": ["910000000000"],
        }
    )


def _body() -> str:
    return (
        "CallUUID=call-test&From=910000000001&To=910000000000&"
        "Direction=inbound&CallStatus=ringing&ParentAuthID=MA_TEST"
    )


def _payload() -> dict[str, str]:
    return {
        "CallUUID": "call-test",
        "From": "910000000001",
        "To": "910000000000",
        "Direction": "inbound",
        "CallStatus": "ringing",
        "ParentAuthID": "MA_TEST",
    }


def _signed_headers(body: str) -> dict[str, str]:
    timestamp = str(int(time.time()))
    signature = hmac.new(
        b"test-auth-token",
        f"{timestamp}.{body}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return {
        "x-vobiz-signature": signature,
        "x-vobiz-timestamp": timestamp,
    }


@pytest.mark.asyncio
async def test_verify_inbound_signature_accepts_unsigned_vobiz_webhook():
    result = await _provider().verify_inbound_signature(
        "https://example.test/api/v1/telephony/inbound/run",
        _payload(),
        {},
        _body(),
    )

    assert result is True


@pytest.mark.asyncio
async def test_verify_inbound_signature_accepts_incomplete_vobiz_headers():
    result = await _provider().verify_inbound_signature(
        "https://example.test/api/v1/telephony/inbound/run",
        _payload(),
        {"x-vobiz-signature": "present-without-timestamp"},
        _body(),
    )

    assert result is True


@pytest.mark.asyncio
async def test_verify_inbound_signature_accepts_valid_complete_vobiz_headers():
    body = _body()

    result = await _provider().verify_inbound_signature(
        "https://example.test/api/v1/telephony/inbound/run",
        _payload(),
        _signed_headers(body),
        body,
    )

    assert result is True


@pytest.mark.asyncio
async def test_verify_inbound_signature_rejects_invalid_complete_vobiz_headers():
    body = _body()
    headers = _signed_headers(body)
    headers["x-vobiz-signature"] = "invalid"

    result = await _provider().verify_inbound_signature(
        "https://example.test/api/v1/telephony/inbound/run",
        _payload(),
        headers,
        body,
    )

    assert result is False


def test_normalize_call_cost_uses_current_inr_cdr_fields():
    result = VobizProvider._normalize_call_cost(
        {
            "data": {
                "billsec": 42,
                "cost": 0.45,
                "currency": "INR",
                "duration": 47,
                "status": "completed",
                "total_cost": 0.45,
            },
            "success": True,
        },
        source="cdr",
    )

    assert result["currency"] == "INR"
    assert result["cost_inr"] == 0.45
    assert result["cost_usd"] == 0.0
    assert result["duration"] == 42
    assert result["source"] == "cdr"


def test_normalize_call_cost_handles_legacy_minor_unit_cdr_fields():
    result = VobizProvider._normalize_call_cost(
        {
            "cost": 156,
            "currency": "USD",
            "ratePerMinute": 30,
            "billableSeconds": 312,
            "status": "answered",
        },
        source="legacy_call_endpoint",
    )

    assert result["currency"] == "USD"
    assert result["cost_usd"] == 1.56
    assert result["rate_usd_per_minute"] == 0.3
    assert result["duration"] == 312


def test_estimate_call_cost_uses_call_duration_and_billing_increment():
    result = VobizProvider._estimate_call_cost_from_pricing(
        call_id="sip-call",
        pricing={
            "currency": "INR",
            "rate_per_minute": "0.38",
            "billing_increment_seconds": 60,
            "minimum_duration_seconds": 0,
        },
        source_error=None,
        duration_seconds=96,
    )

    assert result["duration"] == 120
    assert result["cost_inr"] == pytest.approx(0.76)
    assert result["estimated"] is True


def _cdr(**overrides):
    return {
        "uuid": "vobiz-uuid-1",
        "call_direction": "outbound",
        "destination_number": "+917013744935",
        "start_time": "2026-12-01T09:51:50Z",
        "billsec": 96,
        "cost": 0.76,
        "total_cost": 0.76,
        "currency": "INR",
        "sip_call_id": "LKfullCallId123",
        **overrides,
    }


@pytest.mark.asyncio
async def test_sip_trunk_call_cost_matches_cdr_by_sip_call_id(monkeypatch):
    from datetime import UTC, datetime
    from unittest.mock import AsyncMock

    provider = _provider()
    list_cdrs = AsyncMock(return_value=[_cdr()])
    monkeypatch.setattr(provider, "_list_cdrs", list_cdrs)

    result = await provider.get_sip_trunk_call_cost(
        sip_call_id="LKfullCallId123",
        remote_number="+917013744935",
        direction="outbound",
        started_at=datetime(2026, 12, 1, 9, 51, 44, tzinfo=UTC),
        duration_seconds=96,
    )

    assert result["cost_inr"] == 0.76
    assert result["call_id"] == "vobiz-uuid-1"
    assert result["source"] == "cdr_sip_call_id"
    assert "estimated" not in result or not result["estimated"]
    params = list_cdrs.await_args_list[0].args[2]
    assert params["sip_call_id"] == "LKfullCallId123"
    assert params["start_date"] == "2026-11-30"
    assert params["end_date"] == "2026-12-02"


@pytest.mark.asyncio
async def test_sip_trunk_call_cost_falls_back_to_number_and_time(monkeypatch):
    from datetime import UTC, datetime
    from unittest.mock import AsyncMock

    provider = _provider()
    far = _cdr(uuid="other-call", start_time="2026-12-01T08:27:12Z")
    near = _cdr(uuid="this-call", sip_call_id="carrier-id")
    list_cdrs = AsyncMock(return_value=[far, near])
    monkeypatch.setattr(provider, "_list_cdrs", list_cdrs)

    result = await provider.get_sip_trunk_call_cost(
        sip_call_id=None,
        remote_number="+917013744935",
        direction="outbound",
        started_at=datetime(2026, 12, 1, 9, 51, 44, tzinfo=UTC),
        duration_seconds=96,
    )

    assert result["call_id"] == "this-call"
    assert result["source"] == "cdr_number_match"
    params = list_cdrs.await_args_list[0].args[2]
    assert params["to_number"] == "7013744935"
    assert params["call_direction"] == "outbound"


@pytest.mark.asyncio
async def test_sip_trunk_call_cost_estimates_when_cdr_pending(monkeypatch):
    from datetime import UTC, datetime
    from unittest.mock import AsyncMock

    provider = _provider()
    monkeypatch.setattr(provider, "_list_cdrs", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        provider,
        "_fetch_account_pricing",
        AsyncMock(
            return_value={
                "currency": "INR",
                "rate_per_minute": 0.38,
                "billing_increment_seconds": 60,
            }
        ),
    )

    result = await provider.get_sip_trunk_call_cost(
        sip_call_id="LKfullCallId123",
        remote_number="+917013744935",
        direction="outbound",
        started_at=datetime(2026, 12, 1, 9, 51, 44, tzinfo=UTC),
        duration_seconds=96,
    )

    assert result["cdr_pending"] is True
    assert result["estimated"] is True
    assert result["cost_inr"] == pytest.approx(0.76)
