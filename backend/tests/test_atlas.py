"""Focused tests for ATLAS memory semantics.

These cover the behaviours the system makes claims about: identity never merges
on weak evidence, merges are audited, changes use time hysteresis, answers are
grounded or refuse, and metrics behave as documented.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.db import Database, utc_now  # noqa: E402
from atlas.evaluation import metrics  # noqa: E402
from atlas.memory import store  # noqa: E402
from atlas.memory.changes import SceneTracker  # noqa: E402
from atlas.memory.identity import IdentityResolver  # noqa: E402
from atlas.reasoning.answer import AnswerEngine  # noqa: E402


def make_frame(value: int = 0, height: int = 180, width: int = 320) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


@pytest.fixture()
def db(tmp_path: Path) -> Database:
    return Database(tmp_path / "atlas-test.db")


def add_session(db: Database, name: str = "test session") -> int:
    return store.create_session(
        db,
        name=name,
        source_type="test",
        started_at="2026-12-02T10:00:00+00:00",
        status="complete",
    )


def add_object_with_observation(
    db: Database,
    session_id: int,
    label: str = "laptop",
    vector: np.ndarray | None = None,
    box: tuple[float, float, float, float] = (0.2, 0.2, 0.4, 0.4),
    t_sec: float = 0.0,
) -> int:
    vector = vector if vector is not None else np.eye(8, dtype=np.float32)[0]
    object_id = store.create_object(
        db,
        label=label,
        canonical_name=store.next_canonical_name(db, label),
        timestamp=utc_now(),
        prototype=vector,
        confidence=0.8,
    )
    observation_id = store.add_observation(
        db,
        session_id=session_id,
        object_id=object_id,
        track_id=1,
        frame_index=int(t_sec * 10),
        t_sec=t_sec,
        observed_at=f"2026-12-02T10:00:{int(t_sec) % 60:02d}+00:00",
        label=label,
        confidence=0.9,
        identity_confidence=0.9,
        identity_state="confirmed",
        box=box,
        embedding=vector,
        thumbnail_path="evidence/test.jpg",
        evidence_path="evidence/test.jpg",
        zone="middle-center",
    )
    assert observation_id > 0
    store.refresh_object_stats(db, object_id)
    return object_id


# ---------------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------------
def test_identity_keeps_ambiguous_match_as_hypothesis(db: Database) -> None:
    session_id = add_session(db)
    base = np.zeros(8, dtype=np.float32)
    base[0] = 1.0
    object_id = add_object_with_observation(db, session_id, vector=base)

    # cosine 0.80 sits between the low (0.74) and high (0.88) thresholds.
    query = np.zeros(8, dtype=np.float32)
    query[0] = 0.80
    query[1] = 0.60
    # cosine(query, base) = 0.80 after normalisation
    query /= np.linalg.norm(query)

    resolver = IdentityResolver(db, high=0.88, low=0.74)
    decision = resolver.resolve(label="laptop", embedding=base)
    assert decision.state == "confirmed"
    assert decision.object_id == object_id

    # A different class never matches on label-scoped candidates.
    other = resolver.resolve(label="bottle", embedding=base)
    assert other.object_id != object_id

    observation = db.query_one("SELECT id FROM observations LIMIT 1")
    assert observation is not None
    ambiguous = resolver.resolve(
        label="laptop", embedding=query, observation_id=int(observation["id"])
    )
    assert ambiguous.state == "hypothesis"
    assert ambiguous.object_id != object_id
    hypotheses = store.list_hypotheses(db, state="open")
    assert hypotheses, "ambiguous match must be preserved as an open hypothesis"


def test_merge_moves_observations_and_writes_audit(db: Database) -> None:
    session_id = add_session(db)
    winner = add_object_with_observation(db, session_id, t_sec=1)
    loser = add_object_with_observation(db, session_id, t_sec=2)

    resolver = IdentityResolver(db)
    result = resolver.merge(winner, loser, "test merge")
    assert result["moved_observations"] == 1
    assert store.get_object(db, loser)["status"] == "merged"

    moved = db.query("SELECT object_id FROM observations")
    assert all(int(row["object_id"]) == winner for row in moved)

    audit = db.query_one(
        "SELECT action FROM audit_log WHERE entity_id = ? ORDER BY id DESC", (winner,)
    )
    assert audit is not None and audit["action"] == "identity_merge"


def test_merge_rejects_self(db: Database) -> None:
    session_id = add_session(db)
    object_id = add_object_with_observation(db, session_id)
    with pytest.raises(ValueError):
        IdentityResolver(db).merge(object_id, object_id, "nonsense")


# ---------------------------------------------------------------------------
# change detection
# ---------------------------------------------------------------------------
def test_scene_tracker_suppresses_baseline_and_uses_time_hysteresis() -> None:
    tracker = SceneTracker()
    frame = make_frame(20)
    item = {
        "object_id": 1,
        "label": "laptop",
        "name": "Laptop 1",
        "box": (0.2, 0.2, 0.4, 0.4),
        "confidence": 0.9,
        "stable": True,
        "globally_new": True,
    }

    # Present from the start of the session: baseline, not an appearance.
    changes = tracker.observe(frame=frame, items=[item], frame_index=0, observed_at="t0", t_sec=0.0)
    assert [c.kind for c in changes] == []

    # Absent for less than the hysteresis window: no disappearance yet.
    changes = tracker.observe(frame=frame, items=[], frame_index=12, observed_at="t1", t_sec=2.0)
    assert [c.kind for c in changes] == []

    # Absent long enough: one disappearance with a timestamp for the event row.
    changes = tracker.observe(frame=frame, items=[], frame_index=60, observed_at="t2", t_sec=9.0)
    assert [c.kind for c in changes] == ["disappear"]
    assert changes[0].meta["t_sec"] == 9.0
    assert "no longer visible" in changes[0].description

    # Coming back is a reappearance, not a new object.
    changes = tracker.observe(frame=frame, items=[item], frame_index=70, observed_at="t3", t_sec=10.0)
    assert [c.kind for c in changes] == ["appear"]
    assert "reappeared" in changes[0].description


def test_scene_tracker_reports_move_of_appearing_object() -> None:
    tracker = SceneTracker()
    frame = make_frame(20)
    first = {
        "object_id": 2, "label": "book", "name": "Book 1",
        "box": (0.1, 0.1, 0.2, 0.2), "confidence": 0.9, "stable": True, "globally_new": False,
    }
    second = dict(first, box=(0.5, 0.5, 0.6, 0.6))
    tracker.observe(frame=frame, items=[first], frame_index=0, observed_at="t0", t_sec=0.0)
    changes = tracker.observe(frame=frame, items=[second], frame_index=1, observed_at="t1", t_sec=1.0)
    assert [c.kind for c in changes] == ["move"]


# ---------------------------------------------------------------------------
# reasoning
# ---------------------------------------------------------------------------
def test_answer_is_grounded_and_refuses_unknown(db: Database) -> None:
    session_id = add_session(db)
    add_object_with_observation(db, session_id)

    engine = AnswerEngine(db)
    grounded = engine.answer("when did you last see the laptop")
    assert grounded["grounded"] is True
    assert grounded["evidence"], "a grounded answer must cite evidence"
    assert grounded["intent"] == "last_seen"

    refusal = engine.answer("what did the cat eat yesterday")
    assert refusal["grounded"] is False
    assert "no memory" in refusal["answer"].lower() or "can only answer" in refusal["answer"].lower()

    missing = engine.answer("where is the submarine")
    assert missing["grounded"] is False


def test_count_and_summary_are_grounded(db: Database) -> None:
    session_id = add_session(db)
    add_object_with_observation(db, session_id, label="chair")
    engine = AnswerEngine(db)
    count = engine.answer("how many chairs have you seen")
    assert count["grounded"] is True
    assert "1 chair" in count["answer"]

    summary = engine.answer("what do you remember")
    assert summary["grounded"] is True
    assert "object identities" in summary["answer"]


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def test_detection_and_identity_metrics() -> None:
    records = [
        {"frame_index": 0, "t_sec": 0.0, "box": (0, 0, 10, 10), "identity": "a", "confidence": 0.9},
        {"frame_index": 1, "t_sec": 1.0, "box": (0, 0, 10, 10), "identity": "a", "confidence": 0.9},
    ]
    truth = {
        0: [{"key": "k1", "label": "laptop", "box": (0, 0, 10, 10)}],
        1: [{"key": "k1", "label": "laptop", "box": (0, 0, 10, 10)}],
    }
    score = metrics.score_detections(records, truth)
    assert score.true_positives == 2
    assert score.precision == 1.0 and score.recall == 1.0
    identity = metrics.score_identity(score)
    assert identity["purity"] == 1.0
    assert identity["id_switches"] == 0


def test_event_matching_respects_kind_label_and_time() -> None:
    predicted = [
        {"kind": "appear", "label": "backpack", "t_sec": 15.0},
        {"kind": "move", "label": "laptop", "t_sec": 40.0},
    ]
    expected = [
        {"kind": "appear", "label": "backpack", "t_sec": 16.0},
        {"kind": "disappear", "label": "bottle", "t_sec": 13.0},
    ]
    result = metrics.match_events(predicted, expected, tolerance=5.0)
    assert result["matched"] == 1
    assert result["predicted"] == 2
    assert result["expected"] == 2


# ---------------------------------------------------------------------------
# api
# ---------------------------------------------------------------------------
def test_api_health_and_ask(tmp_path: Path) -> None:
    httpx = pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from atlas.api.app import create_app
    from atlas.config import Settings

    settings = Settings(data_dir=tmp_path, detector="classical", embedder="local")
    app = create_app(settings)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["detector"] == "classical"

        objects = client.get("/api/objects")
        assert objects.status_code == 200
        assert objects.json()["objects"] == []

        answer = client.post("/api/ask", json={"question": "what did the cat eat yesterday"})
        assert answer.status_code == 200
        assert answer.json()["grounded"] is False

        status = client.get("/api/status")
        assert status.status_code == 200
        assert status.json()["capabilities"]["gpu_required"] is False


# --------------------------------------------------------------------------
# training and enrollment
# --------------------------------------------------------------------------
def test_dimension_weights_prefer_the_informative_dimension() -> None:
    from atlas.train.metric import fit_dimension_weights

    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(6), 20)
    X = rng.normal(0.0, 0.02, size=(len(labels), 12))
    X[:, 0] += labels / 5.0 * 1.5
    weights = fit_dimension_weights(X, labels)
    assert weights.shape == (12,)
    assert int(np.argmax(weights)) == 0
    assert weights[0] > float(weights[1:].mean())


def test_lda_projection_increases_class_separation() -> None:
    from atlas.train.metric import fit_lda_projection

    rng = np.random.default_rng(1)
    centers = rng.normal(size=(8, 20))
    X = np.vstack([center + rng.normal(0, 0.35, size=(30, 20)) for center in centers])
    y = np.repeat(np.arange(8), 30)

    def gap(matrix: np.ndarray) -> float:
        unit = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        similarity = unit @ unit.T
        same = y[:, None] == y[None, :]
        np.fill_diagonal(same, False)
        different = ~same
        np.fill_diagonal(different, False)
        return float(similarity[same].mean() - similarity[different].mean())

    projection = fit_lda_projection(X, y, rank=6, shrinkage=0.3)
    assert projection.shape == (20, 6)
    assert gap(X @ projection) > gap(X)


def test_calibration_respects_the_false_merge_budget() -> None:
    from atlas.train.metric import calibrate_thresholds

    rng = np.random.default_rng(2)
    positives = rng.normal(0.82, 0.06, size=400)
    negatives = rng.normal(0.55, 0.08, size=400)
    high, low, details = calibrate_thresholds(positives, negatives, max_false_merge=0.02)
    assert low < high
    assert float((negatives >= high).mean()) <= 0.03
    assert details["separation"] > 0
    assert details["positive_pairs"] == 400


def test_training_pipeline_registers_an_active_model(db: Database, tmp_path: Path) -> None:
    from atlas.config import Settings
    from atlas.train import registry
    from atlas.train.pipeline import train_identity_model

    settings = Settings(data_dir=tmp_path / "data", embedder="local", detector="classical")
    result = train_identity_model(
        db,
        settings,
        instances_per_class=5,
        views_per_instance=4,
        validation_instances=2,
        seed=1,
    )
    assert result["model_version"] >= 1
    row = registry.active_model_row(db)
    assert row is not None
    assert row["active"] == 1
    rank = int(row["rank"])
    assert rank >= 0  # small datasets can legitimately select plain cosine
    loaded = registry.load_metric(row)
    assert loaded.projection.shape[0] == int(row["dim"])
    if rank >= 2:
        assert loaded.projection.shape[1] == rank
    assert 0.25 <= loaded.high <= 0.995
    assert result["identity"]["held_out"]["trained"]["positives"] > 20
    # The reported held-out number is a real measurement, not a constant.
    assert 0.0 <= result["identity"]["held_out"]["trained"]["decision_accuracy"] <= 1.0


def test_enrolled_object_is_recognised_and_resolver_uses_it(db: Database, tmp_path: Path) -> None:
    from atlas.config import Settings
    from atlas.embed import create_embedder
    from atlas.train.enroll import enroll_object
    from atlas.train.runtime import enrolled_bank, match_enrolled

    settings = Settings(data_dir=tmp_path / "data", embedder="local", detector="classical")
    embedder = create_embedder(settings)

    photo = np.zeros((240, 320, 3), dtype=np.uint8)
    photo[:, :] = (30, 30, 34)
    photo[40:200, 60:260] = (40, 60, 200)   # orange-red mug body
    photo[40:70, 60:260] = (240, 240, 245)  # light rim

    result = enroll_object(db, settings, name="my mug", images=[photo], embedder=embedder)
    assert result.object_id > 0
    assert result.prototypes >= 2
    assert 0.3 <= result.threshold <= 0.96

    bank = enrolled_bank(db)
    assert bank and bank[0]["object_id"] == result.object_id

    same = embedder.embed(photo[40:200, 60:260])
    hit = match_enrolled(bank, same, None)
    assert hit is not None and hit[0]["object_id"] == result.object_id

    resolver = IdentityResolver(db)
    decision = resolver.resolve(label="cup", embedding=same)
    assert decision.object_id == result.object_id
    assert decision.state == "confirmed"

    stranger = np.full((240, 320, 3), (200, 40, 40), dtype=np.uint8)
    assert match_enrolled(bank, embedder.embed(stranger[40:200, 60:260]), None) is None


def test_purge_removes_session_evidence_and_orphan_objects(db: Database, tmp_path: Path) -> None:
    from atlas.config import Settings
    from atlas.maintenance import purge, storage_report

    settings = Settings(data_dir=tmp_path / "data", embedder="local", detector="classical")
    session_id = store.create_session(
        db,
        name="old session",
        source_type="demo",
        started_at="2026-01-01T00:00:00+00:00",
        status="complete",
    )
    db.execute(
        "UPDATE sessions SET ended_at = ? WHERE id = ?",
        ("2026-01-01T00:00:10+00:00", session_id),
    )
    obj = store.create_object(
        db,
        label="cup",
        canonical_name="Cup 1",
        timestamp=utc_now(),
        prototype=np.zeros(4, dtype=np.float32),
        confidence=0.8,
    )
    folder = settings.evidence_dir / f"session_{session_id:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "frame.jpg").write_bytes(b"x" * 4096)
    relative = f"evidence/session_{session_id:04d}/frame.jpg"
    store.add_observation(
        db,
        session_id=session_id,
        object_id=obj,
        track_id=1,
        frame_index=0,
        t_sec=0.0,
        observed_at="2026-01-01T00:00:05+00:00",
        label="cup",
        confidence=0.9,
        identity_confidence=0.9,
        identity_state="confirmed",
        box=(0.1, 0.1, 0.4, 0.4),
        embedding=np.zeros(4, dtype=np.float32),
        thumbnail_path=relative,
        evidence_path=relative,
    )

    report = storage_report(db, settings)
    assert report["areas"]["evidence"]["bytes"] >= 4096
    assert report["counts"]["sessions"] == 1

    preview = purge(db, settings, older_than_days=0, dry_run=True)
    assert preview["reclaimable_bytes"] >= 4096
    assert folder.exists()
    assert db.scalar("SELECT COUNT(*) FROM sessions") == 1

    done = purge(db, settings, older_than_days=0, dry_run=False)
    assert done["sessions_removed"] == 1
    assert not folder.exists()
    assert db.scalar("SELECT COUNT(*) FROM sessions") == 0
    assert db.scalar("SELECT COUNT(*) FROM observations") == 0
    assert db.scalar("SELECT COUNT(*) FROM objects") == 0
