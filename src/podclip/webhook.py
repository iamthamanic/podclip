"""Optional webhook notification for n8n / Metricool after clip export."""
from __future__ import annotations

from typing import Any

import httpx


def notify_webhook(
    webhook_url: str,
    payload: dict[str, Any],
    timeout_seconds: float = 15.0,
) -> dict[str, Any]:
    """POST exported clip metadata & file paths to n8n / Metricool webhook."""
    if not webhook_url:
        return {"sent": False, "reason": "WEBHOOK_URL not configured"}

    with httpx.Client(timeout=timeout_seconds) as client:
        resp = client.post(webhook_url, json=payload)
        resp.raise_for_status()
        return {
            "sent": True,
            "status_code": resp.status_code,
            "url": webhook_url,
        }
