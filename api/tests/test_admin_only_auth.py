from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from api import constants
from api.routes import auth as auth_routes
from api.schemas.auth import LoginRequest, SignupRequest
from api.services.auth import admin_bootstrap
from api.utils.auth import hash_password, verify_password

ADMIN_EMAIL = "admin@example.com"
ADMIN_PASSWORD = "Admin-Pass-1"


@pytest.fixture(autouse=True)
def admin_env(monkeypatch):
    monkeypatch.setattr(constants, "ADMIN_EMAIL", ADMIN_EMAIL)
    monkeypatch.setattr(constants, "ADMIN_PASSWORD", ADMIN_PASSWORD)
    monkeypatch.setattr(auth_routes, "capture_event", lambda **_: None)


def _user(email, password, is_superuser):
    return SimpleNamespace(
        id=1,
        email=email,
        password_hash=hash_password(password),
        is_superuser=is_superuser,
        selected_organization_id=3,
        provider_id="p1",
    )


@pytest.mark.asyncio
async def test_signup_is_disabled():
    with pytest.raises(HTTPException) as exc:
        await auth_routes.signup(
            SignupRequest(email="x@example.com", password="whatever123", name="X")
        )
    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_non_admin_cannot_login(monkeypatch):
    user = _user("someone@example.com", "pw123456", is_superuser=False)
    monkeypatch.setattr(
        auth_routes,
        "db_client",
        SimpleNamespace(get_user_by_email=AsyncMock(return_value=user)),
    )
    with pytest.raises(HTTPException) as exc:
        await auth_routes.login(
            LoginRequest(email="someone@example.com", password="pw123456")
        )
    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_other_superuser_cannot_login(monkeypatch):
    user = _user("other-admin@example.com", "pw123456", is_superuser=True)
    monkeypatch.setattr(
        auth_routes,
        "db_client",
        SimpleNamespace(get_user_by_email=AsyncMock(return_value=user)),
    )
    with pytest.raises(HTTPException) as exc:
        await auth_routes.login(
            LoginRequest(email="other-admin@example.com", password="pw123456")
        )
    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_admin_can_login(monkeypatch):
    user = _user(ADMIN_EMAIL, ADMIN_PASSWORD, is_superuser=True)
    monkeypatch.setattr(
        auth_routes,
        "db_client",
        SimpleNamespace(get_user_by_email=AsyncMock(return_value=user)),
    )
    res = await auth_routes.login(
        LoginRequest(email=ADMIN_EMAIL, password=ADMIN_PASSWORD)
    )
    assert res.token
    assert res.user.is_superuser is True


@pytest.mark.asyncio
async def test_ensure_admin_user_creates_admin(monkeypatch):
    created = SimpleNamespace(
        id=9, email=ADMIN_EMAIL, is_superuser=False, selected_organization_id=None
    )
    db = SimpleNamespace(
        get_user_by_email=AsyncMock(return_value=None),
        create_user_with_email=AsyncMock(return_value=created),
        update_user_superuser=AsyncMock(),
    )
    assign = AsyncMock()
    setup = AsyncMock()
    monkeypatch.setattr(admin_bootstrap, "db_client", db)
    monkeypatch.setattr(admin_bootstrap, "assign_user_to_managed_organization", assign)
    monkeypatch.setattr(admin_bootstrap, "ensure_default_user_setup", setup)

    await admin_bootstrap.ensure_admin_user()

    kwargs = db.create_user_with_email.await_args.kwargs
    assert kwargs["email"] == ADMIN_EMAIL
    assert verify_password(ADMIN_PASSWORD, kwargs["password_hash"])
    db.update_user_superuser.assert_awaited_once_with(9, True)
    assign.assert_awaited_once()
    setup.assert_awaited_once()


@pytest.mark.asyncio
async def test_ensure_admin_user_is_idempotent(monkeypatch):
    user = _user(ADMIN_EMAIL, ADMIN_PASSWORD, is_superuser=True)
    db = SimpleNamespace(
        get_user_by_email=AsyncMock(return_value=user),
        create_user_with_email=AsyncMock(),
        update_user_superuser=AsyncMock(),
        update_user_password=AsyncMock(),
    )
    monkeypatch.setattr(admin_bootstrap, "db_client", db)

    await admin_bootstrap.ensure_admin_user()

    db.create_user_with_email.assert_not_awaited()
    db.update_user_superuser.assert_not_awaited()
    db.update_user_password.assert_not_awaited()


@pytest.mark.asyncio
async def test_ensure_admin_user_resets_changed_password(monkeypatch):
    user = _user(ADMIN_EMAIL, "old-password", is_superuser=False)
    db = SimpleNamespace(
        get_user_by_email=AsyncMock(return_value=user),
        update_user_superuser=AsyncMock(),
        update_user_password=AsyncMock(),
    )
    monkeypatch.setattr(admin_bootstrap, "db_client", db)

    await admin_bootstrap.ensure_admin_user()

    db.update_user_superuser.assert_awaited_once_with(1, True)
    new_hash = db.update_user_password.await_args.args[1]
    assert verify_password(ADMIN_PASSWORD, new_hash)


@pytest.mark.asyncio
async def test_ensure_admin_user_noop_without_env(monkeypatch):
    monkeypatch.setattr(constants, "ADMIN_EMAIL", "")
    db = SimpleNamespace(get_user_by_email=AsyncMock())
    monkeypatch.setattr(admin_bootstrap, "db_client", db)

    await admin_bootstrap.ensure_admin_user()

    db.get_user_by_email.assert_not_awaited()
