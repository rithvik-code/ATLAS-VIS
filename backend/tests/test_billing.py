"""Tests for the optional paid-access gate.

These check the parts that must not be wrong: unsubscribed requests are blocked,
a signed cookie opens the memory, tampering and expiry are rejected, and an
unconfigured install stays as open as it was before billing existed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.api.app import create_app  # noqa: E402
from atlas.billing import COOKIE_NAME  # noqa: E402
from atlas.config import Settings  # noqa: E402


def make_settings(tmp_path: Path, **overrides) -> Settings:
    base: dict = {
        "data_dir": tmp_path,
        "paywall": "on",
        "stripe_secret_key": "sk_test_dummy",
        "stripe_price_id": "price_dummy",
        "access_secret": "test-secret",
        "detector": "classical",
        "embedder": "local",
        "log_level": "WARNING",
    }
    base.update(overrides)
    return Settings(**base)


@pytest.fixture()
def gated(tmp_path: Path):
    app = create_app(make_settings(tmp_path))
    with TestClient(app) as client:
        yield app, client


def test_gate_blocks_memory_routes(gated) -> None:
    app, client = gated
    blocked = client.get("/api/status")
    assert blocked.status_code == 402
    assert blocked.json()["paywall"] is True
    assert client.get("/api/objects").status_code == 402
    # Monitoring and the paywall's own endpoints stay reachable.
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/billing/config").json()["enabled"] is True
    assert client.get("/api/billing/status").json()["entitled"] is False


def test_signed_cookie_grants_access(gated) -> None:
    app, client = gated
    billing = app.state.runtime.billing
    billing.grant("paid@example.com", status="active", subscription_id="sub_1")
    client.cookies.set(COOKIE_NAME, billing.issue("paid@example.com"))
    assert client.get("/api/status").status_code == 200
    assert client.get("/api/billing/status").json()["email"] == "paid@example.com"


def test_tampered_cookie_is_rejected(gated) -> None:
    app, client = gated
    billing = app.state.runtime.billing
    billing.grant("paid@example.com", status="active")
    token = billing.issue("paid@example.com")
    forged = token[:-1] + ("0" if token[-1] != "0" else "1")
    client.cookies.set(COOKIE_NAME, forged)
    assert client.get("/api/status").status_code == 402


def test_expired_period_and_canceled_are_denied(gated) -> None:
    app, client = gated
    billing = app.state.runtime.billing
    billing.grant("late@example.com", status="active", period_end="2020-01-01T00:00:00+00:00")
    client.cookies.set(COOKIE_NAME, billing.issue("late@example.com"))
    assert client.get("/api/status").status_code == 402

    billing.grant("gone@example.com", status="canceled")
    client.cookies.set(COOKIE_NAME, billing.issue("gone@example.com"))
    assert client.get("/api/status").status_code == 402


def test_webhook_requires_a_signature(gated) -> None:
    app, client = gated
    # No signing secret configured: refuse rather than trust the body.
    assert client.post("/api/billing/webhook", json={"type": "checkout.session.completed"}).status_code == 400


def test_checkout_reports_missing_configuration(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path, stripe_price_id=""))
    with TestClient(app) as client:
        response = client.post("/api/billing/checkout")
        assert response.status_code == 503
        assert "ATLAS_STRIPE_PRICE_ID" in response.json()["detail"]


def test_unconfigured_install_stays_open(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path, paywall="auto", stripe_secret_key="", stripe_price_id=""))
    with TestClient(app) as client:
        assert client.get("/api/billing/status").json()["enabled"] is False
        assert client.get("/api/status").status_code == 200
