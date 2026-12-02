"""Seed the single admin account that is allowed to sign in."""

from loguru import logger

from api import constants
from api.db import db_client
from api.services.auth.depends import ensure_default_user_setup
from api.services.auth.managed_org import assign_user_to_managed_organization
from api.utils.auth import hash_password, verify_password


async def ensure_admin_user() -> None:
    """Create or update the admin user from ADMIN_EMAIL / ADMIN_PASSWORD.

    Idempotent: creates the user if missing, otherwise makes sure it is a
    superuser and that its password matches ADMIN_PASSWORD.
    """
    email = constants.ADMIN_EMAIL
    password = constants.ADMIN_PASSWORD
    if not email or not password:
        logger.info("ADMIN_EMAIL/ADMIN_PASSWORD not set; skipping admin bootstrap")
        return

    user = await db_client.get_user_by_email(email)
    if user is None:
        user = await db_client.create_user_with_email(
            email=email, password_hash=hash_password(password)
        )
        await db_client.update_user_superuser(user.id, True)
        user.is_superuser = True
        await assign_user_to_managed_organization(user)
        try:
            await ensure_default_user_setup(user)
        except Exception:
            logger.warning("Failed to create default setup for admin", exc_info=True)
        logger.info("Created admin user")
        return

    if not user.is_superuser:
        await db_client.update_user_superuser(user.id, True)
        user.is_superuser = True
    if not user.password_hash or not verify_password(password, user.password_hash):
        await db_client.update_user_password(user.id, hash_password(password))
        logger.info("Admin password updated from ADMIN_PASSWORD")
    if not user.selected_organization_id:
        await assign_user_to_managed_organization(user)
