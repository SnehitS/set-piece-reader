"""Prediction CLI.

    python -m setpiece.predict.cli train <corners_dir> [--out models/predict/model.pkl]
    python -m setpiece.predict.cli evaluate <corners_dir> [--splits N] [--half-life H]
    python -m setpiece.predict.cli predict <model.pkl> <record.json> [--top-k 5]

`corners_dir` holds per-corner `CornerRecord` JSON files (`data/corners/*.json`). Records
outside the Arteta-era Arsenal scope fail schema validation and are skipped with a warning.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from setpiece.predict.evaluate import METHODS, cross_validate, plot_reliability, recency_weights
from setpiece.predict.features import season_index
from setpiece.predict.models import (
    DEFAULT_MODEL_PATH,
    TARGET_TITLES,
    CornerPredictor,
    format_distribution,
)
from setpiece.schema import CornerRecord, check_sources


def load_records(corners_dir) -> list[CornerRecord]:
    records = []
    for p in sorted(Path(corners_dir).glob("*.json")):
        try:
            records.append(CornerRecord.load(p))
        except Exception as e:  # noqa: BLE001 - report and skip bad files
            print(f"skipping {p.name}: {e}", file=sys.stderr)
    if not records:
        raise SystemExit(f"no corner records found in {corners_dir}")
    if check_sources(records) == "synthetic":
        print("note: training/evaluating on SYNTHETIC corners", file=sys.stderr)
    return records


def _train(args) -> int:
    records = load_records(args.corners_dir)
    w = recency_weights([season_index(r.season) for r in records], args.half_life)
    model = CornerPredictor(model=args.model, class_weight=args.class_weight).fit(records, w)
    out = model.save(args.out)
    print(f"trained {args.model} on {len(records)} corners; targets: {', '.join(model.models_)}")
    print(f"saved {out}")
    return 0


def _evaluate(args) -> int:
    records = load_records(args.corners_dir)
    n_matches = len({r.match_id for r in records})
    split = "leave-one-match-out" if args.splits is None else f"GroupKFold({args.splits})"
    print(f"{len(records)} corners from {n_matches} matches; {split}")
    res = cross_validate(
        records,
        methods=args.methods.split(","),
        n_splits=args.splits,
        recency_half_life=args.half_life,
        class_weight=args.class_weight,
        routine_source=args.routine_source,
    )
    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(res.metrics.round(3).to_string(index=False))
    if args.csv:
        res.metrics.to_csv(args.csv, index=False)
    if args.plot_dir:
        d = Path(args.plot_dir)
        d.mkdir(parents=True, exist_ok=True)
        for t in res.classes:
            plot_reliability(res, t, d / f"reliability_{t}.png")
        print(f"reliability plots in {d}")
    return 0


def _predict(args) -> int:
    model = CornerPredictor.load(args.model)
    record = CornerRecord.load(args.record)
    print(f"{record.corner_id}: side {record.side}, taker {record.taker or '?'}")
    for target, dist in model.predict_proba(record).items():
        title = TARGET_TITLES.get(target, target)
        print(f"{title}: {format_distribution(dist, args.top_k)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="setpiece.predict.cli", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="fit a CornerPredictor on all records")
    tr.add_argument("corners_dir")
    tr.add_argument("--out", default=str(DEFAULT_MODEL_PATH))
    tr.add_argument("--model", choices=["lgbm", "logreg"], default="lgbm")
    tr.add_argument("--half-life", type=float, default=None, help="recency half-life (seasons)")
    tr.add_argument("--class-weight", choices=["balanced"], default=None)
    tr.set_defaults(func=_train)

    ev = sub.add_parser("evaluate", help="grouped CV: models vs baselines")
    ev.add_argument("corners_dir")
    ev.add_argument("--splits", type=int, default=None, help="GroupKFold k (default: LOMO)")
    ev.add_argument("--methods", default=",".join(METHODS))
    ev.add_argument("--half-life", type=float, default=None)
    ev.add_argument("--class-weight", choices=["balanced"], default=None)
    ev.add_argument("--routine-source", choices=["fold", "stored"], default="fold",
                    help="routine labels: cluster per training fold (default) or use the "
                         "records' stored routine_id (human-named routines)")
    ev.add_argument("--csv", default=None)
    ev.add_argument("--plot-dir", default=None)
    ev.set_defaults(func=_evaluate)

    pr = sub.add_parser("predict", help="ranked distributions for one corner")
    pr.add_argument("model")
    pr.add_argument("record")
    pr.add_argument("--top-k", type=int, default=5)
    pr.set_defaults(func=_predict)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
