"""Paid access for a hosted ATLAS instance.

ATLAS is local-first and deliberately has no accounts. When it is put on a public
URL, this module adds the smallest gate that can charge for access:

* Stripe Checkout (subscription mode) is the only way money moves,
* one SQLite table records who currently has access,
* a signed, httpOnly cookie lets a paying browser back in without an account.

Nothing here switches on unless ``ATLAS_PAYWALL=on`` or both
``ATLAS_STRIPE_SECRET_KEY`` and ``ATLAS_STRIPE_PRICE_ID`` are set, so a local
install stays exactly as open as it was before.

The gate is per-browser, not per-person: there is no password, no email loop and
no session store beyond the cookie. That is intentional — it protects a shared
demo, not a multi-tenant product.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

from atlas.config import Settings
from atlas.db import Database, utc_now

logger = logging.getLogger(__name__)

COOKIE_NAME = "atlas_access"
COOKIE_MAX_AGE = 60 * 60 * 24 * 7  # re-checked against Stripe; a week of offline
ACTIVE_STATUSES = {"active", "trialing"}


class BillingUnavailable(RuntimeError):
    """Billing is switched on but cannot run (missing key, price or signature)."""


# --------------------------------------------------------------------------
# signing helpers
# --------------------------------------------------------------------------
def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _iso(ts: Any) -> str | None:
    """Stripe timestamps are unix seconds; store the same ISO shape as the DB."""
    try:
        return datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat(timespec="seconds")
    except (TypeError, ValueError, OSError):
        return None


def _normalise(email: str | None) -> str:
    return (email or "").strip().lower()


class Billing:
    def __init__(self, settings: Settings, db: Database) -> None:
        self.settings = settings
        self.db = db
        # Without an explicit secret the Stripe key is the signing key, so setup
        # stays at two variables. Rotating the Stripe key signs everyone out.
        self.secret = settings.access_secret or hashlib.sha256(
            (settings.stripe_secret_key or "atlas-open-access").encode("utf-8")
        ).hexdigest()
        self.secure_cookie = settings.public_url.startswith("https://")

    # -- state -----------------------------------------------------------
    @property
    def enabled(self) -> bool:
        mode = self.settings.paywall.strip().lower()
        if mode == "off":
            return False
        if mode == "on":
            return True
        return bool(self.settings.stripe_secret_key and self.settings.stripe_price_id)

    @property
    def price_label(self) -> str:
        return self.settings.price_label

    def public_config(self, origin: str) -> dict:
        return {
            "enabled": self.enabled,
            "price_label": self.price_label,
            "origin": origin,
            "mode": "subscription",
            "provider": "stripe",
            "configured": bool(self.settings.stripe_secret_key and self.settings.stripe_price_id),
        }

    # -- tokens ----------------------------------------------------------
    def issue(self, email: str) -> str:
        payload = {"e": _normalise(email), "x": int(time.time()) + COOKIE_MAX_AGE}
        body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        signature = hmac.new(self.secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
        return f"{_b64(body)}.{signature}"

    def read(self, token: str | None) -> str | None:
        if not token or "." not in token:
            return None
        head, signature = token.rsplit(".", 1)
        try:
            body = _unb64(head)
        except (ValueError, TypeError):
            return None
        expected = hmac.new(self.secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return None
        try:
            payload = json.loads(body)
            if int(payload.get("x", 0)) < time.time():
                return None
            email = _normalise(payload.get("e"))
        except (ValueError, TypeError):
            return None
        return email or None

    # -- entitlements ----------------------------------------------------
    def grant(
        self,
        email: str,
        *,
        status: str,
        customer_id: str | None = None,
        subscription_id: str | None = None,
        period_end: str | None = None,
    ) -> None:
        email = _normalise(email)
        if not email:
            raise BillingUnavailable("Stripe did not return an email for this checkout")
        now = utc_now()
        self.db.execute(
            "INSERT INTO entitlements(email, status, customer_id, subscription_id,"
            " current_period_end, created_at, updated_at) VALUES (?,?,?,?,?,?,?)"
            " ON CONFLICT(email) DO UPDATE SET"
            " status = excluded.status,"
            " customer_id = COALESCE(excluded.customer_id, entitlements.customer_id),"
            " subscription_id = COALESCE(excluded.subscription_id, entitlements.subscription_id),"
            " current_period_end = COALESCE(excluded.current_period_end, entitlements.current_period_end),"
            " updated_at = excluded.updated_at",
            (email, status, customer_id, subscription_id, period_end, now, now),
        )
        self.db.audit("entitlement", None, "granted", after={"email": email, "status": status})

    def entitlement(self, email: str | None) -> dict | None:
        email = _normalise(email)
        if not email:
            return None
        row = self.db.query_one("SELECT * FROM entitlements WHERE email = ?", (email,))
        if row is None:
            return None
        record = dict(row)
        if record["status"] not in ACTIVE_STATUSES:
            return None
        period_end = record.get("current_period_end")
        if period_end and period_end < utc_now():
            return None
        return record

    def status_from_email(self, email: str | None) -> dict:
        record = self.entitlement(email)
        return {
            "enabled": self.enabled,
            "entitled": record is not None,
            "email": record["email"] if record else None,
            "status": record["status"] if record else None,
            "current_period_end": record["current_period_end"] if record else None,
            "price_label": self.price_label,
        }

    def status(self, request) -> dict:
        email = self.read(request.cookies.get(COOKIE_NAME))
        return self.status_from_email(email)

    def has_access(self, request) -> bool:
        if not self.enabled:
            return True
        email = self.read(request.cookies.get(COOKIE_NAME))
        return self.entitlement(email) is not None

    # -- Stripe ----------------------------------------------------------
    def _stripe(self):
        try:
            import stripe
        except ImportError as exc:  # pragma: no cover - depends on install
            raise BillingUnavailable(
                "the 'stripe' package is not installed (pip install -r backend/requirements.txt)"
            ) from exc
        if not self.settings.stripe_secret_key:
            raise BillingUnavailable("ATLAS_STRIPE_SECRET_KEY is not set")
        stripe.api_key = self.settings.stripe_secret_key
        return stripe

    def checkout_url(self, origin: str) -> str:
        stripe = self._stripe()
        if not self.settings.stripe_price_id:
            raise BillingUnavailable("ATLAS_STRIPE_PRICE_ID is not set")
        session = stripe.checkout.Session.create(
            mode="subscription",
            line_items=[{"price": self.settings.stripe_price_id, "quantity": 1}],
            success_url=f"{origin}/?checkout=success&session_id={{CHECKOUT_SESSION_ID}}",
            cancel_url=f"{origin}/?checkout=cancelled",
            allow_promotion_codes=True,
            client_reference_id="atlas",
        )
        url = session.get("url")
        if not url:
            raise BillingUnavailable("Stripe returned a checkout session without a URL")
        return url

    def complete_checkout(self, session_id: str) -> str:
        """Verify a finished checkout with Stripe and grant access. Returns email."""
        stripe = self._stripe()
        session = stripe.checkout.Session.retrieve(session_id, expand=["subscription"])
        paid = session.get("payment_status") in {"paid", "no_payment_required"}
        if session.get("status") != "complete" and not paid:
            raise BillingUnavailable("this checkout has not completed yet")
        if session.get("mode") != "subscription":
            raise BillingUnavailable("this checkout was not a subscription")
        email = _normalise((session.get("customer_details") or {}).get("email"))
        if not email:
            raise BillingUnavailable("Stripe did not return an email for this checkout")
        subscription = session.get("subscription")
        if isinstance(subscription, dict):
            self.grant(
                email,
                status=str(subscription.get("status") or "active"),
                customer_id=session.get("customer"),
                subscription_id=subscription.get("id"),
                period_end=_iso(subscription.get("current_period_end")),
            )
        else:
            # Not expanded (older API responses): the webhook fills in the rest.
            self.grant(
                email,
                status="active",
                customer_id=session.get("customer"),
                subscription_id=subscription if isinstance(subscription, str) else None,
            )
        return email

    def handle_webhook(self, payload: bytes, signature: str | None) -> dict:
        stripe = self._stripe()
        secret = self.settings.stripe_webhook_secret
        if not secret:
            # An unsigned endpoint would let anyone grant themselves access, so
            # refuse instead of trusting the body.
            raise BillingUnavailable("ATLAS_STRIPE_WEBHOOK_SECRET is not set")
        try:
            event = stripe.Webhook.construct_event(payload, signature or "", secret)
        except Exception as exc:
            raise BillingUnavailable(f"invalid Stripe signature: {exc}") from exc

        kind = event.get("type")
        data = (event.get("data") or {}).get("object") or {}
        if kind == "checkout.session.completed":
            email = _normalise((data.get("customer_details") or {}).get("email"))
            subscription = data.get("subscription")
            if email and isinstance(subscription, dict):
                self.grant(
                    email,
                    status=str(subscription.get("status") or "active"),
                    customer_id=data.get("customer"),
                    subscription_id=subscription.get("id"),
                    period_end=_iso(subscription.get("current_period_end")),
                )
            elif email:
                self.grant(email, status="active", customer_id=data.get("customer"))
        elif kind in {"customer.subscription.updated", "customer.subscription.deleted"}:
            self._sync_subscription(data)
        return {"received": True, "type": kind}

    def _sync_subscription(self, subscription: dict) -> None:
        row = self.db.query_one(
            "SELECT email FROM entitlements WHERE subscription_id = ? OR customer_id = ?",
            (subscription.get("id"), subscription.get("customer")),
        )
        if row is None:
            logger.info("Stripe subscription %s is not attached to an entitlement", subscription.get("id"))
            return
        self.grant(
            row["email"],
            status=str(subscription.get("status") or "canceled"),
            customer_id=subscription.get("customer"),
            subscription_id=subscription.get("id"),
            period_end=_iso(subscription.get("current_period_end")),
        )
