"""Central configuration for ATLAS.

Every value can be overridden with an ``ATLAS_``-prefixed environment variable
(see ``.env.example``). Defaults are tuned for a CPU-only laptop.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(f"ATLAS_{name}", default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name, "1" if default else "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class Settings:
    """Runtime settings shared by the API, pipeline and evaluation harness."""

    # --- storage ---------------------------------------------------------
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    database_path: Path | None = None
    evidence_dir: Path | None = None
    uploads_dir: Path | None = None
    models_dir: Path | None = None

    # --- detection -------------------------------------------------------
    # auto | onnx | yolo | classical. `auto` prefers the ONNX YOLOv8 model (no
    # torch, small enough for a 512 MB host), then Ultralytics, then classical.
    detector: str = "auto"
    yolo_model: str = "yolov8n.pt"
    onnx_model: str = "models/yolov8n.onnx"
    yolo_imgsz: int = 640
    yolo_conf: float = 0.30
    device: str = "cpu"  # cpu | cuda | auto
    # COCO classes ATLAS is allowed to remember. Everything a room can hold is
    # kept; the long tail (traffic lights, sports gear) is not.
    class_allowlist: tuple[str, ...] = (
        "person", "bicycle", "car", "motorcycle", "bus", "truck", "bench",
        "cat", "dog", "backpack", "handbag", "suitcase", "bottle", "wine glass",
        "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
        "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
        "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv",
        "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush",
    )

    # --- tracking / identity --------------------------------------------
    track_iou_threshold: float = 0.25
    track_max_age_frames: int = 12
    track_min_hits: int = 2
    reid_high: float = 0.88      # auto-accept same physical object
    reid_low: float = 0.74       # preserve hypothesis, never merge
    embedding_dim: int = 256

    # --- sampling / compression -----------------------------------------
    sample_min_gap_sec: float = 0.75
    sample_max_gap_sec: float = 6.0
    scene_change_threshold: float = 0.055
    max_frames_per_video: int = 6000
    process_width: int = 960
    max_observations_per_object_session: int = 40
    thumbnail_width: int = 480
    evidence_width: int = 960
    jpeg_quality: int = 85

    # --- embeddings ------------------------------------------------------
    embedder: str = "auto"  # auto | clip | local
    clip_model: str = "openai/clip-vit-base-patch32"
    allow_model_download: bool = False

    # --- reasoning -------------------------------------------------------
    vlm_enabled: bool = False
    vlm_model: str = "Qwen/Qwen2-VL-2B-Instruct"

    # --- billing (optional) ----------------------------------------------
    # off | auto | on. `auto` enables the paywall only when a Stripe key and
    # price are both present, so a local install stays open by default.
    paywall: str = "auto"
    stripe_secret_key: str = ""
    stripe_price_id: str = ""
    stripe_webhook_secret: str = ""
    price_label: str = "$5 / month"
    public_url: str = ""
    access_secret: str = ""

    # --- runtime ---------------------------------------------------------
    log_level: str = "INFO"
    cors_origins: tuple[str, ...] = ("http://localhost:5175", "http://127.0.0.1:5175", "http://localhost:5173", "http://127.0.0.1:5173")

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.database_path = Path(self.database_path or self.data_dir / "atlas.db")
        self.evidence_dir = Path(self.evidence_dir or self.data_dir / "evidence")
        self.uploads_dir = Path(self.uploads_dir or self.data_dir / "uploads")
        self.models_dir = Path(self.models_dir or self.data_dir / "models")
        for directory in (self.data_dir, self.evidence_dir, self.uploads_dir, self.models_dir):
            directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def load(cls) -> "Settings":
        """Build settings from the environment (optionally loaded from .env)."""
        _load_dotenv(PROJECT_ROOT / ".env")
        data_dir = Path(_env("DATA_DIR", str(PROJECT_ROOT / "data")))
        return cls(
            data_dir=data_dir,
            detector=_env("DETECTOR", "auto"),
            yolo_model=_env("YOLO_MODEL", "yolov8n.pt"),
            onnx_model=_env("ONNX_MODEL", "models/yolov8n.onnx"),
            yolo_imgsz=_env_int("YOLO_IMGSZ", 640),
            yolo_conf=_env_float("YOLO_CONF", 0.30),
            device=_env("DEVICE", "cpu"),
            track_iou_threshold=_env_float("TRACK_IOU", 0.25),
            track_min_hits=_env_int("TRACK_MIN_HITS", 2),
            reid_high=_env_float("REID_HIGH", 0.90),
            reid_low=_env_float("REID_LOW", 0.74),
            embedding_dim=_env_int("EMBEDDING_DIM", 256),
            sample_min_gap_sec=_env_float("SAMPLE_MIN_GAP", 0.75),
            sample_max_gap_sec=_env_float("SAMPLE_MAX_GAP", 6.0),
            scene_change_threshold=_env_float("SCENE_CHANGE_THRESHOLD", 0.055),
            process_width=_env_int("PROCESS_WIDTH", 960),
            max_observations_per_object_session=_env_int(
                "MAX_OBS_PER_OBJECT_SESSION", 40
            ),
            embedder=_env("EMBEDDER", "auto"),
            clip_model=_env("CLIP_MODEL", "openai/clip-vit-base-patch32"),
            allow_model_download=_env_bool("ALLOW_MODEL_DOWNLOAD", False),
            vlm_enabled=_env_bool("VLM_ENABLED", False),
            log_level=_env("LOG_LEVEL", "INFO"),
            paywall=_env("PAYWALL", "auto"),
            stripe_secret_key=_env("STRIPE_SECRET_KEY", ""),
            stripe_price_id=_env("STRIPE_PRICE_ID", ""),
            stripe_webhook_secret=_env("STRIPE_WEBHOOK_SECRET", ""),
            price_label=_env("PRICE_LABEL", "$5 / month"),
            public_url=_env("PUBLIC_URL", "").rstrip("/"),
            access_secret=_env("ACCESS_SECRET", ""),
        )


def _load_dotenv(path: Path) -> None:
    """Minimal .env reader (no dependency); existing env vars win."""
    if not path.exists():
        return
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)
    except OSError:
        return


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings.load()
    return _settings
