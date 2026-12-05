"""Command-line entry point for ATLAS.

    python -m atlas.cli serve              # start the API on 127.0.0.1:8000
    python -m atlas.cli seed-demo          # build the offline demo memory
    python -m atlas.cli eval               # run the research evaluation
    python -m atlas.cli train              # fit + validate the identity model
    python -m atlas.cli enroll --name "mug" --images photos/
    python -m atlas.cli stats              # print a memory summary
    python -m atlas.cli ask "where is the laptop"
"""

from __future__ import annotations

import argparse
import json
import sys

from atlas.config import Settings, get_settings
from atlas.db import Database


def _db(settings: Settings) -> Database:
    return Database(settings.database_path)


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "atlas.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level.lower(),
    )
    return 0


def cmd_seed_demo(args: argparse.Namespace) -> int:
    from atlas.detect.classical import ClassicalDetector
    from atlas.embed import create_embedder
    from atlas.ingest.demo import seed_demo
    from atlas.logging_setup import configure_logging
    from atlas.memory.engine import MemoryEngine

    settings = get_settings()
    configure_logging(settings.log_level)
    db = _db(settings)
    engine = MemoryEngine(db, settings, ClassicalDetector(), create_embedder(settings))
    results = seed_demo(db=db, settings=settings, engine=engine, overwrite=not args.keep)
    print(json.dumps(results, indent=2, default=str))
    from atlas.memory import store

    print(json.dumps(store.overview_stats(db), indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from atlas.evaluation.harness import run_evaluation

    settings = get_settings()
    db = _db(settings)
    results = run_evaluation(
        db, settings, frame_stride=args.stride, include_baselines=not args.no_baselines
    )
    print(json.dumps(results, indent=2, default=str))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from atlas.logging_setup import configure_logging
    from atlas.train.pipeline import train_identity_model

    settings = get_settings()
    configure_logging(settings.log_level)
    db = _db(settings)
    results = train_identity_model(
        db,
        settings,
        instances_per_class=args.instances,
        views_per_instance=args.views,
        validation_instances=args.val_instances,
        seed=args.seed,
        activate=not args.no_activate,
    )
    print(json.dumps(results, indent=2, default=str))
    return 0


def cmd_enroll(args: argparse.Namespace) -> int:
    from pathlib import Path

    from atlas.detect import create_detector
    from atlas.logging_setup import configure_logging
    from atlas.train.enroll import enroll_object

    settings = get_settings()
    configure_logging(settings.log_level)
    db = _db(settings)
    files: list[Path] = []
    for entry in args.images:
        path = Path(entry)
        if path.is_dir():
            files.extend(
                p for p in sorted(path.iterdir())
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            )
        elif path.exists():
            files.append(path)
    if not files:
        print(json.dumps({"error": "no images found"}))
        return 2
    result = enroll_object(
        db,
        settings,
        name=args.name,
        images=files,
        label=args.label,
        detector=create_detector(settings),
    )
    print(json.dumps(result.as_dict(), indent=2))
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    from atlas.train.pipeline import training_status

    settings = get_settings()
    db = _db(settings)
    print(json.dumps(training_status(db), indent=2, default=str))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    from atlas.memory import store

    settings = get_settings()
    db = _db(settings)
    print(json.dumps(store.overview_stats(db), indent=2))
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from atlas.reasoning.answer import AnswerEngine

    settings = get_settings()
    db = _db(settings)
    print(json.dumps(AnswerEngine(db).answer(" ".join(args.question)), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="atlas", description="ATLAS visual memory system")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8010)
    serve.add_argument("--reload", action="store_true")
    serve.add_argument("--log-level", default="info")
    serve.set_defaults(func=cmd_serve)

    seed = sub.add_parser("seed-demo", help="ingest the deterministic demo scenes")
    seed.add_argument("--keep", action="store_true", help="keep existing demo sessions")
    seed.set_defaults(func=cmd_seed_demo)

    evaluation = sub.add_parser("eval", help="run the reproducible evaluation")
    evaluation.add_argument("--stride", type=int, default=3, help="process every Nth frame")
    evaluation.add_argument("--no-baselines", action="store_true")
    evaluation.set_defaults(func=cmd_eval)

    train = sub.add_parser("train", help="fit and validate the identity model")
    train.add_argument("--instances", type=int, default=26, help="instances per class")
    train.add_argument("--views", type=int, default=16, help="views per instance")
    train.add_argument("--val-instances", type=int, default=12, help="held-out instances per class")
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--no-activate", action="store_true")
    train.set_defaults(func=cmd_train)

    enroll = sub.add_parser("enroll", help="teach ATLAS one of your own objects")
    enroll.add_argument("--name", required=True)
    enroll.add_argument("--label", default=None)
    enroll.add_argument("--images", nargs="+", required=True)
    enroll.set_defaults(func=cmd_enroll)

    models = sub.add_parser("models", help="show trained models and enrolled objects")
    models.set_defaults(func=cmd_models)

    stats = sub.add_parser("stats", help="print memory statistics")
    stats.set_defaults(func=cmd_stats)

    ask = sub.add_parser("ask", help="ask a question against stored memory")
    ask.add_argument("question", nargs="+")
    ask.set_defaults(func=cmd_ask)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
