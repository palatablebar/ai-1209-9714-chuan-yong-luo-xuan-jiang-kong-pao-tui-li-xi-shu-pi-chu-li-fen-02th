"""Command-line interface for prop_cav_reduce."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Sequence

from prop_cav_reduce.coordinator import HydroCoordinator
from prop_cav_reduce.http_api import create_server
from prop_cav_reduce.prop_parity_suite.service import run_linear_benchmark


def _default_db_path() -> str:
    explicit = os.environ.get("PROP_DB_PATH")
    if explicit:
        return explicit
    data_dir = os.environ.get("PROP_DATA_DIR")
    if data_dir:
        return str(Path(data_dir) / "hydro_ledger.sqlite3")
    return ":memory:"


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with demo, bench, fault-replay, and serve."""
    parser = argparse.ArgumentParser(
        prog="prop_cav_reduce.cli",
        description="Marine propeller cavitation tunnel coefficient sharded reduction service",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run an end-to-end cavitation tunnel batch demo")
    demo_p.add_argument("--db-path", default=":memory:", help="SQLite WAL path or :memory:")

    bench_p = sub.add_parser("bench", help="Run linear O(N) scaling and tracemalloc benchmark")
    bench_p.add_argument("--items", type=int, default=1500, help="Total tunnel samples")
    bench_p.add_argument("--batch-size", type=int, default=50, help="Micro-batch size")
    bench_p.add_argument("--seed", type=int, default=42, help="Deterministic seed")

    replay_p = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Replay numerical, padding, spike, and rollback fault scenarios",
    )
    replay_p.add_argument("--db-path", default=":memory:", help="SQLite WAL path or :memory:")

    predict_p = sub.add_parser(
        "predict",
        help="Predict a sparse target condition's Kt/Kq or wait for supplemental taps",
    )
    predict_p.add_argument("--target-run", action="append", default=None, help="Target tunnel run id")
    predict_p.add_argument(
        "--target-point",
        default=None,
        help="Target operating point as J,sigma,Re,P/D (use * for an unspecified channel)",
    )
    predict_p.add_argument("--neighbor-run", action="append", default=None, help="Pin donor tunnel run id")
    predict_p.add_argument("--items", type=int, default=70, help="Synthetic cross-run samples")
    predict_p.add_argument("--seed", type=int, default=2026, help="Deterministic seed")
    predict_p.add_argument("--db-path", default=":memory:", help="SQLite WAL path or :memory:")

    serve_p = sub.add_parser("serve", help="Start the ThreadingHTTPServer API")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind address")
    serve_p.add_argument("--port", type=int, default=8000, help="Listen port")
    serve_p.add_argument("--db-path", default=None, help="SQLite WAL database path")
    return parser


def _parse_target_point(raw: str | None) -> tuple[float | None, ...] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("--target-point must have exactly 4 comma-separated channels")
    return tuple(None if p == "*" else float(p) for p in parts)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the selected CLI subcommand and emit JSON diagnostics."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        coord = HydroCoordinator(db_path=args.db_path)
        try:
            output = coord.run_demo()
        finally:
            coord.close()
        print(json.dumps(output, indent=2, ensure_ascii=True))
        return 0

    if args.command == "bench":
        metrics = run_linear_benchmark(items=args.items, batch_size=args.batch_size, seed=args.seed)
        print(json.dumps(asdict(metrics), indent=2, ensure_ascii=True))
        return 0

    if args.command in {"fault-replay", "fuzz"}:
        coord = HydroCoordinator(db_path=args.db_path)
        try:
            output = coord.run_fault_replay()
        finally:
            coord.close()
        print(json.dumps(output, indent=2, ensure_ascii=True))
        return 0 if output.get("all_passed") else 1

    if args.command == "predict":
        from prop_cav_reduce.prop_parity_suite import generate_synthetic_tunnel_runs

        coord = HydroCoordinator(db_path=args.db_path)
        try:
            samples = generate_synthetic_tunnel_runs(args.items, seed=args.seed, include_padding=True)
            target_point = _parse_target_point(args.target_point)
            target_runs = tuple(args.target_run or ())
            if not target_runs and target_point is None:
                target_runs = ("RUN-000",)
            # Thin the target run so the neighbour-donation path is exercised.
            if target_runs and not args.target_point:
                target_set = set(target_runs)
                kept = 0
                thinned = []
                for s in samples:
                    if s.run_id in target_set:
                        if kept < 3:
                            thinned.append(s)
                            kept += 1
                    else:
                        thinned.append(s)
                samples = thinned
            payload = {
                "batch_id": f"PREDICT-{args.seed}",
                "samples": [asdict(s) for s in samples],
                "target_runs": list(target_runs),
                "neighbor_runs": list(args.neighbor_run or ()),
            }
            if target_point is not None:
                payload["target_point"] = list(target_point)
            output = coord.predict_condition(payload)
        finally:
            coord.close()
        print(json.dumps(output, indent=2, ensure_ascii=True))
        return 0

    if args.command == "serve":
        db_path = args.db_path or _default_db_path()
        coord = HydroCoordinator(db_path=db_path)
        server = create_server(args.host, args.port, coord)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
