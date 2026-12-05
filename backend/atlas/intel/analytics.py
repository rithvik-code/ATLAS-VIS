"""Analytics that turn remembered evidence into understanding.

Design rules
------------
* Every number is a SQL aggregate or a simple statistic over stored rows.
* Nothing is extrapolated into the database; the few projections are labelled
  with their method and their caveats.
* Explanations list the signals that were actually recorded. ATLAS does not
  invent per-signal weights it never computed.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Any

from atlas.db import Database

# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------


def _parse(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _round(value: float | None, digits: int = 3) -> float:
    return round(float(value or 0.0), digits)


def _mad(values: list[float]) -> float:
    if not values:
        return 0.0
    center = median(values)
    return median([abs(v - center) for v in values]) or 0.0


def _iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _thresholds(db: Database) -> dict[str, float | None]:
    row = db.query_one("SELECT high, low, version FROM identity_models WHERE active = 1")
    if row is None:
        return {"high": None, "low": None, "version": None}
    return {"high": float(row["high"]), "low": float(row["low"]), "version": int(row["version"])}


# --------------------------------------------------------------------------
# scene composition
# --------------------------------------------------------------------------


def _composition(db: Database) -> list[dict]:
    rows = db.query(
        "SELECT o.label, COUNT(DISTINCT o.id) AS objects,"
        " COUNT(ob.id) AS observations, AVG(ob.confidence) AS mean_confidence,"
        " AVG(ob.identity_confidence) AS mean_identity"
        " FROM objects o LEFT JOIN observations ob ON ob.object_id = o.id"
        " GROUP BY o.label ORDER BY observations DESC"
    )
    return [
        {
            "label": r["label"],
            "objects": int(r["objects"] or 0),
            "observations": int(r["observations"] or 0),
            "mean_confidence": _round(r["mean_confidence"]),
            "mean_identity": _round(r["mean_identity"]),
        }
        for r in rows
    ]


def _zones(db: Database) -> list[dict]:
    rows = db.query(
        "SELECT COALESCE(zone, 'unzoned') AS zone, COUNT(*) AS observations,"
        " COUNT(DISTINCT object_id) AS objects"
        " FROM observations GROUP BY COALESCE(zone, 'unzoned') ORDER BY observations DESC"
    )
    return [
        {"zone": r["zone"], "observations": int(r["observations"]), "objects": int(r["objects"] or 0)}
        for r in rows
    ]


def _identity_health(db: Database) -> dict:
    states = db.query(
        "SELECT identity_state, COUNT(*) AS n FROM observations"
        " WHERE object_id IS NOT NULL GROUP BY identity_state"
    )
    by_state = {r["identity_state"]: int(r["n"]) for r in states}
    total = sum(by_state.values())
    open_hyp = int(db.scalar("SELECT COUNT(*) FROM identity_hypotheses WHERE state='open'", default=0))
    enrolled = int(db.scalar("SELECT COUNT(*) FROM enrolled_objects", default=0))
    mean_conf = float(db.scalar("SELECT AVG(identity_confidence) FROM objects", default=0.0) or 0.0)
    return {
        "observations": total,
        "confirmed": by_state.get("confirmed", 0),
        "hypothesis": by_state.get("hypothesis", 0),
        "tentative": by_state.get("tentative", 0),
        "resolved_ratio": _round((by_state.get("confirmed", 0) / total) if total else 0.0),
        "open_hypotheses": open_hyp,
        "enrolled_objects": enrolled,
        "mean_identity_confidence": _round(mean_conf),
    }


def _activity(db: Database) -> list[dict]:
    rows = db.query(
        "SELECT CAST(substr(observed_at, 12, 2) AS INTEGER) AS hour, COUNT(*) AS observations"
        " FROM observations GROUP BY hour ORDER BY hour"
    )
    seen = {int(r["hour"]): int(r["observations"]) for r in rows if r["hour"] is not None}
    return [{"hour": h, "observations": seen.get(h, 0)} for h in range(24)]


def _forecast(db: Database, activity: list[dict]) -> dict:
    """Robust day-ahead projection.

    Method: hourly means across the days that actually contain observations,
    rescaled by how the most recent day compares with the average day. This is
    a seasonal-naive trend projection, not a trained time-series model.
    """
    days = db.query(
        "SELECT substr(observed_at, 1, 10) AS day, COUNT(*) AS n FROM observations"
        " GROUP BY day ORDER BY day"
    )
    if not days:
        return {
            "available": False,
            "method": "seasonal-naive (hourly means, recent-day trend)",
            "caveat": "No observations stored yet, so there is nothing to project.",
            "points": [],
        }
    counts = [int(d["n"]) for d in days]
    mean_day = sum(counts) / len(counts)
    recent = counts[-1]
    trend = max(0.5, min(2.0, recent / mean_day)) if mean_day > 0 else 1.0
    points = [
        {"hour": p["hour"], "expected": int(round(p["observations"] / len(days) * trend))}
        for p in activity
    ]
    return {
        "available": True,
        "method": "seasonal-naive (hourly means, recent-day trend)",
        "days_observed": len(days),
        "recent_day_factor": _round(trend),
        "total_expected_tomorrow": sum(p["expected"] for p in points),
        "caveat": (
            "Projection from the days currently in memory. With few days it mirrors"
            " the recent day and should be read as a baseline, not a prediction."
        ),
        "points": points,
    }


def _recurrence(db: Database) -> list[dict]:
    rows = db.query(
        "SELECT id, canonical_name, label, observation_count, session_count,"
        " identity_confidence, first_seen, last_seen FROM objects"
        " WHERE session_count > 1 ORDER BY session_count DESC, observation_count DESC LIMIT 40"
    )
    return [
        {
            "object_id": int(r["id"]),
            "name": r["canonical_name"],
            "label": r["label"],
            "sessions": int(r["session_count"] or 0),
            "observations": int(r["observation_count"] or 0),
            "confidence": _round(r["identity_confidence"]),
            "first_seen": r["first_seen"],
            "last_seen": r["last_seen"],
        }
        for r in rows
    ]


# --------------------------------------------------------------------------
# anomaly detection
# --------------------------------------------------------------------------


def _anomalies(db: Database) -> list[dict]:
    """Flag conditions that a human should look at, each with its own evidence.

    The rules are deliberately simple and inspectable: fragmentation, weak
    identity, duplicate boxes, low-quality evidence and stale memory.
    """
    out: list[dict] = []
    objects = [
        dict(r)
        for r in db.query(
            "SELECT id, label, canonical_name, observation_count, session_count,"
            " identity_confidence, last_seen FROM objects"
        )
    ]
    if not objects:
        return out

    # 1. a label split into many identities (the dominant real failure mode)
    by_label: dict[str, list[dict]] = {}
    for obj in objects:
        by_label.setdefault(obj["label"], []).append(obj)
    for label, group in by_label.items():
        counts = [int(o["observation_count"] or 0) for o in group]
        if len(group) < 2:
            continue
        center = median(counts) or 1
        weak = [o for o in group if int(o["observation_count"] or 0) <= max(1, center * 0.34)]
        if len(weak) < 2:
            continue
        out.append(
            {
                "kind": "identity_fragmentation",
                "severity": "high" if len(weak) >= 3 else "medium",
                "title": f"{label} split across {len(group)} identities",
                "detail": (
                    f"{len(weak)} of {len(group)} {label} identities hold at most "
                    f"{max(1, int(center * 0.34))} observations while the median identity holds {int(center)}. "
                    "That usually means short tracks or an appearance threshold that is too strict."
                ),
                "object_ids": [int(o["id"]) for o in group],
                "evidence_object": int(weak[0]["id"]),
                "metric": {
                    "identities": len(group),
                    "fragmented": len(weak),
                    "median_observations": int(center),
                },
            }
        )

    # 2. identities whose stored confidence is an outlier inside this corpus.
    # The stored value is a blended detector/identity confidence, *not* a match
    # similarity, so it is compared with the corpus, never with the match threshold.
    stored = [float(o["identity_confidence"] or 0.0) for o in objects]
    if len(stored) >= 4:
        center_conf = median(stored)
        spread_conf = _mad(stored)
        cutoff_conf = center_conf - 2 * max(0.02, spread_conf)
        for obj in objects:
            conf = float(obj["identity_confidence"] or 0.0)
            if conf >= cutoff_conf or int(obj["observation_count"] or 0) < 5:
                continue
            out.append(
                {
                    "kind": "weak_identity",
                    "severity": "low",
                    "title": f"{obj['canonical_name']} sits below the corpus confidence",
                    "detail": (
                        f"Stored identity confidence {conf:.2f} against a corpus median of {center_conf:.2f}. "
                        "It stays a separate identity rather than being merged on weak evidence."
                    ),
                    "object_ids": [int(obj["id"])],
                    "evidence_object": int(obj["id"]),
                    "metric": {"confidence": _round(conf), "corpus_median": _round(center_conf)},
                }
            )

    # 3. evidence that never resolved: mostly tentative observations
    unresolved = db.query(
        "SELECT object_id, COUNT(*) AS n,"
        " SUM(CASE WHEN identity_state = 'tentative' THEN 1 ELSE 0 END) AS tentative"
        " FROM observations WHERE object_id IS NOT NULL GROUP BY object_id HAVING n >= 6"
    )
    for row in unresolved:
        ratio = float(row["tentative"] or 0) / max(1, int(row["n"]))
        if ratio < 0.75:
            continue
        obj = next((o for o in objects if int(o["id"]) == int(row["object_id"])), None)
        if obj is None:
            continue
        out.append(
            {
                "kind": "unresolved_evidence",
                "severity": "medium",
                "title": f"{obj['canonical_name']} never resolved an identity",
                "detail": (
                    f"{int(row['tentative'])} of {int(row['n'])} observations stayed tentative. "
                    "The object exists in memory but its appearance never cleared the confirmation threshold."
                ),
                "object_ids": [int(obj["id"])],
                "evidence_object": int(obj["id"]),
                "metric": {"tentative_ratio": _round(ratio), "observations": int(row["n"])},
            }
        )

    # 3. two same-label identities occupying almost the same box
    latest = db.query(
        "SELECT o.object_id, o.session_id, o.label, o.x1, o.y1, o.x2, o.y2, o.observed_at,"
        " ob.canonical_name FROM observations o JOIN objects ob ON ob.id = o.object_id"
        " WHERE o.id IN (SELECT MAX(id) FROM observations WHERE object_id IS NOT NULL GROUP BY object_id)"
    )
    groups: dict[tuple[int, str], list[dict]] = {}
    for row in latest:
        groups.setdefault((int(row["session_id"]), row["label"]), []).append(dict(row))
    for (_session, label), group in groups.items():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                overlap = _iou(
                    [a["x1"], a["y1"], a["x2"], a["y2"]],
                    [b["x1"], b["y1"], b["x2"], b["y2"]],
                )
                if overlap < 0.6:
                    continue
                out.append(
                    {
                        "kind": "duplicate_identity",
                        "severity": "high",
                        "title": f"{label} identities overlap ({overlap:.0%} IoU)",
                        "detail": (
                            f"'{a['canonical_name']}' and '{b['canonical_name']}' occupy the same box in the "
                            "same session. Inspect both and merge only if the evidence supports it."
                        ),
                        "object_ids": [int(a["object_id"]), int(b["object_id"])],
                        "evidence_object": int(a["object_id"]),
                        "metric": {"iou": _round(overlap)},
                    }
                )

    # 4. low-quality evidence relative to the rest of the corpus
    quality = db.query(
        "SELECT object_id, AVG(confidence) AS mean_conf, COUNT(*) AS n FROM observations"
        " WHERE object_id IS NOT NULL GROUP BY object_id"
    )
    values = [float(r["mean_conf"]) for r in quality if r["mean_conf"] is not None]
    if len(values) >= 4:
        center, spread = median(values), _mad(values)
        cutoff = center - 3 * spread if spread > 0 else center - 0.25
        for row in quality:
            mean_conf = float(row["mean_conf"] or 0.0)
            if mean_conf >= cutoff or int(row["n"]) < 4:
                continue
            obj = next((o for o in objects if int(o["id"]) == int(row["object_id"])), None)
            if obj is None:
                continue
            out.append(
                {
                    "kind": "low_quality_evidence",
                    "severity": "low",
                    "title": f"{obj['canonical_name']} has low detection confidence",
                    "detail": (
                        f"Mean detector confidence {mean_conf:.2f} against a corpus median of {center:.2f}. "
                        "Matching on these crops is inherently less reliable."
                    ),
                    "object_ids": [int(obj["id"])],
                    "evidence_object": int(obj["id"]),
                    "metric": {"mean_confidence": _round(mean_conf), "corpus_median": _round(center)},
                }
            )

    # 5. memory that has gone quiet while the corpus moved on
    newest = _parse(db.scalar("SELECT MAX(observed_at) FROM observations"))
    if newest is not None:
        for obj in objects:
            last = _parse(obj["last_seen"])
            if last is None:
                continue
            quiet_hours = (newest - last).total_seconds() / 3600
            if quiet_hours < 24:
                continue
            out.append(
                {
                    "kind": "stale_memory",
                    "severity": "low",
                    "title": f"{obj['canonical_name']} not seen for {quiet_hours:.0f} h",
                    "detail": (
                        "The identity still exists but has no recent evidence. That is either a real "
                        "disappearance or a gap in capture; the change engine records disappearances separately."
                    ),
                    "object_ids": [int(obj["id"])],
                    "evidence_object": int(obj["id"]),
                    "metric": {"quiet_hours": round(quiet_hours, 1)},
                }
            )

    order = {"high": 0, "medium": 1, "low": 2}
    out.sort(key=lambda item: (order.get(item["severity"], 3), item["kind"]))
    return out[:24]


# --------------------------------------------------------------------------
# monocular layout reconstruction
# --------------------------------------------------------------------------


def reconstruct_layout(db: Database, session_id: int | None = None) -> dict:
    """Lift the latest 2D boxes into an estimated floor-plane layout.

    Inverse perspective for a single pinhole camera looking at a ground plane:
    the bottom edge of a box is where the object meets the floor, so its image
    y gives depth up to scale, and its horizontal offset scales with depth.
    This is a *monocular estimate*, not metric 3D and not multi-view geometry.
    """
    clauses = [
        "o.id IN (SELECT MAX(id) FROM observations WHERE object_id IS NOT NULL GROUP BY object_id)"
    ]
    params: list[Any] = []
    if session_id is not None:
        clauses.insert(0, "o.session_id = ?")
        params.append(session_id)
    rows = db.query(
        "SELECT o.object_id, o.label, o.x1, o.y1, o.x2, o.y2, o.zone, o.observed_at,"
        " o.confidence, ob.canonical_name"
        " FROM observations o JOIN objects ob ON ob.id = o.object_id"
        f" WHERE {' AND '.join(clauses)}",
        params,
    )
    anchors = []
    for row in rows:
        x1, y1, x2, y2 = (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))
        cx = (x1 + x2) / 2.0
        # Image y=1 is the camera's near plane, y=0 the horizon in this normalisation.
        depth = 1.0 + (1.0 - max(0.02, min(1.0, y2))) * 3.0
        anchors.append(
            {
                "object_id": int(row["object_id"]),
                "name": row["canonical_name"],
                "label": row["label"],
                "zone": row["zone"],
                "x": round((cx - 0.5) * depth, 3),
                "y": 0.0,
                "z": round(depth, 3),
                "width": round((x2 - x1) * depth, 3),
                "height": round((y2 - y1) * depth, 3),
                "observed_at": row["observed_at"],
                "confidence": _round(row["confidence"]),
            }
        )
    anchors.sort(key=lambda a: a["z"])
    span = max((a["z"] for a in anchors), default=1.0)
    return {
        "anchors": anchors,
        "session_id": session_id,
        "camera": {"model": "pinhole ground-plane inverse", "fov_deg": 60, "depth_span": round(span, 2)},
        "method": "single-view box geometry (monocular estimate)",
        "caveat": (
            "Depth comes from where each box meets the floor in one camera view."
            " Positions are relative, not metric, and no multi-view reconstruction is performed."
        ),
    }


# --------------------------------------------------------------------------
# explainability
# --------------------------------------------------------------------------


def explain_object(db: Database, object_id: int) -> dict | None:
    obj = db.query_one("SELECT * FROM objects WHERE id = ?", (object_id,))
    if obj is None:
        return None
    obj = dict(obj)
    observations = [
        dict(r)
        for r in db.query(
            "SELECT id, session_id, observed_at, label, confidence, identity_confidence,"
            " identity_state, zone, evidence_path, thumbnail_path, meta_json, t_sec,"
            " x1, y1, x2, y2 FROM observations WHERE object_id = ?"
            " ORDER BY datetime(observed_at) DESC LIMIT 400",
            (object_id,),
        )
    ]
    total = len(observations)
    confirmed = sum(1 for o in observations if o["identity_state"] == "confirmed")
    hypothesis = sum(1 for o in observations if o["identity_state"] == "hypothesis")
    sessions = {int(o["session_id"]) for o in observations}
    times = [t for t in (_parse(o["observed_at"]) for o in observations) if t is not None]
    span_hours = (max(times) - min(times)).total_seconds() / 3600 if len(times) > 1 else 0.0
    mean_det = sum(float(o["confidence"]) for o in observations) / total if total else 0.0
    thresholds = _thresholds(db)
    enrolled = db.query_one(
        "SELECT name, threshold, image_count FROM enrolled_objects WHERE object_id = ?", (object_id,)
    )
    sources: dict[str, int] = {}
    for obs in observations:
        if not obs["meta_json"]:
            continue
        try:
            meta = json.loads(obs["meta_json"])
        except (TypeError, ValueError):
            continue
        source = meta.get("identity_source") or meta.get("label_source") or "appearance"
        sources[str(source)] = sources.get(str(source), 0) + 1

    hypotheses = [
        dict(r)
        for r in db.query(
            "SELECT h.id, h.score, h.state, h.reason, h.created_at, h.resolved_at,"
            " o.canonical_name AS candidate_name FROM identity_hypotheses h"
            " JOIN objects o ON o.id = h.candidate_object_id WHERE h.candidate_object_id = ?"
            " ORDER BY h.score DESC LIMIT 20",
            (object_id,),
        )
    ]
    relations = [
        dict(r)
        for r in db.query(
            "SELECT r.predicate, r.state, r.confidence, r.occurrences, r.target_label,"
            " t.canonical_name AS target_name FROM relations r"
            " LEFT JOIN objects t ON t.id = r.target_object_id"
            " WHERE r.subject_object_id = ? ORDER BY r.occurrences DESC LIMIT 20",
            (object_id,),
        )
    ]

    verdict = obj.get("identity_confidence") or 0.0
    signals = [
        {
            "name": "cross-session recurrence",
            "value": len(sessions),
            "reading": "seen in more than one session" if len(sessions) > 1 else "only one session so far",
        },
        {
            "name": "evidence volume",
            "value": total,
            "reading": "enough crops to stabilise the prototype" if total >= 8 else "few crops; prototype is noisy",
        },
        {
            "name": "confirmed ratio",
            "value": round(confirmed / total, 3) if total else 0.0,
            "reading": "most observations resolved confidently"
            if total and confirmed / total >= 0.7
            else "many observations stayed tentative or hypothetical",
        },
        {
            "name": "temporal span",
            "value": round(span_hours, 2),
            "reading": "hours between first and last evidence in this query window",
        },
        {
            "name": "mean detector confidence",
            "value": round(mean_det, 3),
            "reading": "quality of the crops the identity was built from",
        },
    ]

    return {
        "object": {
            "id": int(obj["id"]),
            "label": obj["label"],
            "name": obj["canonical_name"],
            "status": obj.get("status"),
            "identity_confidence": _round(verdict),
            "observation_count": int(obj.get("observation_count") or total),
            "session_count": int(obj.get("session_count") or len(sessions)),
            "first_seen": obj.get("first_seen"),
            "last_seen": obj.get("last_seen"),
        },
        "verdict": {
            "state": "confirmed"
            if total and confirmed / total >= 0.6
            else ("hypothesis" if hypothesis else "tentative"),
            "confidence": _round(verdict),
            "high_threshold": thresholds["high"],
            "low_threshold": thresholds["low"],
            "model_version": thresholds["version"],
            "enrolled": bool(enrolled),
            "enrollment_threshold": _round(enrolled["threshold"]) if enrolled else None,
        },
        "signals": signals,
        "sources": [{"source": k, "observations": v} for k, v in sorted(sources.items(), key=lambda kv: -kv[1])],
        "sessions": sorted(sessions),
        "hypotheses": [
            {
                "id": int(h["id"]),
                "score": _round(h["score"]),
                "state": h["state"],
                "reason": h["reason"],
                "created_at": h["created_at"],
                "resolved_at": h["resolved_at"],
                "candidate": h["candidate_name"],
            }
            for h in hypotheses
        ],
        "relations": [
            {
                "predicate": r["predicate"],
                "state": r["state"],
                "confidence": _round(r["confidence"]),
                "occurrences": int(r["occurrences"] or 0),
                "target": r["target_name"] or r["target_label"],
            }
            for r in relations
        ],
        "evidence": [
            {
                "observation_id": int(o["id"]),
                "observed_at": o["observed_at"],
                "confidence": _round(o["confidence"]),
                "identity_confidence": _round(o["identity_confidence"]),
                "identity_state": o["identity_state"],
                "zone": o["zone"],
                "image": o["evidence_path"] or o["thumbnail_path"],
            }
            for o in observations[:6]
        ],
        "caveats": [
            "These are the signals that were stored at ingestion time; a per-signal weight breakdown is not persisted.",
            "A hypothesis is never upgraded to a merge without more evidence or a human decision.",
        ],
    }


# --------------------------------------------------------------------------
# natural-language visual search
# --------------------------------------------------------------------------


def _parse_time_window(query: str) -> tuple[datetime | None, str | None]:
    now = datetime.now(timezone.utc)
    lowered = query.lower()
    if "today" in lowered:
        return now.replace(hour=0, minute=0, second=0, microsecond=0), "today"
    if "yesterday" in lowered:
        start = (now - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return start, "yesterday"
    if "last hour" in lowered or "past hour" in lowered:
        return now - timedelta(hours=1), "last hour"
    if "this week" in lowered or "last week" in lowered or "past week" in lowered:
        return now - timedelta(days=7), "last 7 days"
    return None, None


def visual_search(db: Database, query: str, limit: int = 40) -> dict:
    """Deterministic retrieval over remembered evidence.

    The query is interpreted with an inspectable set of filters (label, zone,
    time window, identity confidence). This is not an embedding text search;
    returning the interpreted filters keeps the result honest and repeatable.
    """
    raw = (query or "").strip()
    if not raw:
        return {"query": raw, "filters": {}, "matches": [], "interpreted": False, "note": "empty query"}

    lowered = raw.lower()
    since, window_label = _parse_time_window(lowered)
    want_confident = any(word in lowered for word in ("confirmed", "certain", "sure", "high confidence"))

    labels = [r["label"] for r in db.query("SELECT DISTINCT label FROM objects ORDER BY label")]
    zones = [
        r["zone"]
        for r in db.query("SELECT DISTINCT zone FROM observations WHERE zone IS NOT NULL ORDER BY zone")
    ]
    matched_labels = [label for label in labels if label.lower() in lowered]
    matched_zones = [zone for zone in zones if zone.lower() in lowered]

    clauses: list[str] = []
    params: list[Any] = []
    if matched_labels:
        clauses.append("(" + " OR ".join("o.label = ?" for _ in matched_labels) + ")")
        params.extend(matched_labels)
    if matched_zones:
        clauses.append("(" + " OR ".join("o.zone = ?" for _ in matched_zones) + ")")
        params.extend(matched_zones)
    if since is not None:
        clauses.append("datetime(o.observed_at) >= datetime(?)")
        params.append(since.isoformat(timespec="seconds"))
    if want_confident:
        clauses.append("o.identity_state = 'confirmed'")

    # A free-text token that is none of the structured filters still has to do
    # something useful: fall back to a name/label substring search.
    stop = {
        "the", "a", "an", "where", "was", "is", "are", "my", "all", "show", "me", "find",
        "objects", "object", "seen", "in", "on", "at", "with", "and", "of", "to", "last",
        "today", "yesterday", "hour", "week", "past", "this", "confirmed", "certain",
    }
    tokens = [t for t in lowered.replace("?", " ").replace(",", " ").split() if t not in stop]
    free_text: str | None = None
    if not matched_labels and not matched_zones and tokens:
        # A time window alone would otherwise return every observation in it.
        free_text = tokens[0]
        like = f"%{free_text}%"
        clauses.append("(o.label LIKE ? OR ob.canonical_name LIKE ?)")
        params.extend([like, like])

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = db.query(
        "SELECT o.id, o.object_id, o.label, o.zone, o.observed_at, o.confidence,"
        " o.identity_confidence, o.identity_state, o.evidence_path, o.thumbnail_path,"
        " ob.canonical_name FROM observations o JOIN objects ob ON ob.id = o.object_id"
        f" {where} ORDER BY o.identity_confidence DESC, datetime(o.observed_at) DESC LIMIT ?",
        [*params, limit],
    )
    matches = [
        {
            "observation_id": int(r["id"]),
            "object_id": int(r["object_id"]),
            "name": r["canonical_name"],
            "label": r["label"],
            "zone": r["zone"],
            "observed_at": r["observed_at"],
            "confidence": _round(r["confidence"]),
            "identity_confidence": _round(r["identity_confidence"]),
            "identity_state": r["identity_state"],
            "image": r["evidence_path"] or r["thumbnail_path"],
        }
        for r in rows
    ]
    return {
        "query": raw,
        "interpreted": True,
        "filters": {
            "labels": matched_labels,
            "zones": matched_zones,
            "time_window": window_label,
            "identity_state": "confirmed" if want_confident else None,
            "free_text": free_text,
        },
        "total": len(matches),
        "matches": matches,
        "note": (
            "Retrieval applies the filters shown above to stored observations."
            " It does not embed the question, so a paraphrase with no matching"
            " label or zone will return nothing."
        ),
    }


# --------------------------------------------------------------------------
# top-level report
# --------------------------------------------------------------------------


def scene_report(db: Database) -> dict:
    activity = _activity(db)
    composition = _composition(db)
    anomalies = _anomalies(db)
    health = _identity_health(db)
    recurrence = _recurrence(db)
    sessions = db.query(
        "SELECT id, name, source_type, started_at, ended_at, status, processed_frames,"
        " observation_count FROM ("
        "   SELECT s.*, (SELECT COUNT(*) FROM observations o WHERE o.session_id = s.id) AS observation_count"
        "   FROM sessions s ORDER BY datetime(s.started_at) DESC LIMIT 8"
        " )"
    )
    total_obs = health["observations"]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "totals": {
            "sessions": int(db.scalar("SELECT COUNT(*) FROM sessions", default=0)),
            "objects": int(db.scalar("SELECT COUNT(*) FROM objects", default=0)),
            "observations": total_obs,
            "relations": int(db.scalar("SELECT COUNT(*) FROM relations", default=0)),
            "anomalies": len(anomalies),
        },
        "composition": composition,
        "zones": _zones(db),
        "activity": activity,
        "forecast": _forecast(db, activity),
        "identity_health": health,
        "recurrence": recurrence,
        "anomalies": anomalies,
        "layout": reconstruct_layout(db),
        "recent_sessions": [
            {
                "id": int(s["id"]),
                "name": s["name"],
                "source_type": s["source_type"],
                "started_at": s["started_at"],
                "status": s["status"],
                "observations": int(s["observation_count"] or 0),
            }
            for s in sessions
        ],
        "empty": total_obs == 0,
    }
