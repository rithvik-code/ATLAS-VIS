"""Command-line entry point for ATLAS.

    python -m atlas.cli serve              # start the API on 127.0.0.1:8000
    python -m atlas.cli seed-demo          # build the offline demo memory
    python -m atlas.cli eval               # run the research evaluation
    python -m atlas.cli train              # fit + validate the identity model
    python -m atlas.cli enroll --name "mug" --images photos/
    python -m atlas.cli stats              # print a memory summary
    python -m atlas.cli storage            # where data lives and how big it is
    python -m atlas.cli purge --eval       # see what cleanup would free (dry run)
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


def cmd_storage(args: argparse.Namespace) -> int:
    from atlas.maintenance import storage_report

    settings = get_settings()
    db = _db(settings)
    print(json.dumps(storage_report(db, settings), indent=2))
    return 0


def cmd_purge(args: argparse.Namespace) -> int:
    from atlas.maintenance import human_bytes, purge

    settings = get_settings()
    db = _db(settings)
    scoped = bool(
        args.all_sessions
        or args.session_ids
        or args.sessions_older_than is not None
        or args.eval
        or args.uploads
    )
    if not scoped:
        print(
            "No scope given, so nothing was deleted. Choose what to remove:\n"
            "  --sessions-older-than DAYS   forget sessions finished before that age\n"
            "  --session ID [ID ...]        forget specific sessions\n"
            "  --all-sessions               forget every recorded session\n"
            "  --eval                       delete evaluation scratch databases\n"
            "  --uploads                    delete uploaded source files\n"
            "Dry run unless --yes is passed. Run `atlas storage` to see the current sizes."
        )
        return 1
    result = purge(
        db,
        settings,
        older_than_days=args.sessions_older_than,
        all_sessions=args.all_sessions,
        session_ids=args.session_ids,
        include_eval=args.eval,
        include_uploads=args.uploads,
        vacuum=args.vacuum,
        dry_run=not args.yes,
    )
    print(json.dumps(result, indent=2, default=str))
    if result["dry_run"]:
        print(
            f"\nDry run: nothing deleted. This would free {human_bytes(result['reclaimable_bytes'])} "
            f"from {len(result['sessions'])} session(s)."
            "\nRun the same command with --yes to apply it."
        )
    else:
        print(f"\nFreed {human_bytes(result['reclaimable_bytes'])}.")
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

    storage = sub.add_parser("storage", help="show where data is stored and how large it is")
    storage.set_defaults(func=cmd_storage)

    purge = sub.add_parser("purge", help="delete remembered sessions or scratch files")
    purge.add_argument(
        "--sessions-older-than",
        type=float,
        default=None,
        metavar="DAYS",
        help="delete sessions finished more than DAYS ago",
    )
    purge.add_argument("--session", dest="session_ids", type=int, nargs="+", default=None)
    purge.add_argument("--all-sessions", action="store_true")
    purge.add_argument("--eval", action="store_true", help="delete evaluation scratch databases")
    purge.add_argument("--uploads", action="store_true", help="delete uploaded source files")
    purge.add_argument("--vacuum", action="store_true", help="compact the SQLite file afterwards")
    purge.add_argument("--yes", action="store_true", help="actually delete (default is a dry run)")
    purge.set_defaults(func=cmd_purge)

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
