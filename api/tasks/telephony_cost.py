from loguru import logger

from api.services.pricing.workflow_run_cost import (
    refresh_workflow_run_telephony_cost as _refresh,
)


async def refresh_workflow_run_telephony_cost(
    _ctx, workflow_run_id: int, attempt: int = 0
) -> None:
    """Re-check a telephony CDR that was not available when the call ended."""
    try:
        await _refresh(workflow_run_id, attempt)
    except Exception as e:
        logger.error(
            f"Telephony cost refresh failed for workflow run {workflow_run_id}: {e}"
        )
