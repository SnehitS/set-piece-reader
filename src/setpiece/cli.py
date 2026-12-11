"""Command-line entry point: `python -m setpiece.cli <command> ...`.

Commands:
    index-template <path> [--overwrite]          write a header-only corners index CSV
    check-index <path>                           validate a corners index (incl. Arteta scope)
    plot-corner <record.json> <out.png> [--true-side]
    animate <tracks.parquet> <out.gif|out.mp4> [--fps N] [--trail S]
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def _cmd_index_template(a) -> int:
    from setpiece.ingest.index import write_template

    p = write_template(a.path, overwrite=a.overwrite)
    print(f"wrote {p}")
    return 0


def _cmd_check_index(a) -> int:
    from setpiece.ingest.index import load_index
    from setpiece.scope import OutOfScopeError

    try:
        df = load_index(a.path)
    except OutOfScopeError as e:
        print(f"OUT OF SCOPE: {e}", file=sys.stderr)
        return 2
    except (ValueError, FileNotFoundError) as e:
        print(f"INVALID: {e}", file=sys.stderr)
        return 1
    n_match = df["match_id"].nunique()
    print(f"OK: {len(df)} corners from {n_match} matches")
    if len(df):
        print(df.groupby("season").size().rename("corners").to_string())
    return 0


def _cmd_plot_corner(a) -> int:
    import matplotlib

    matplotlib.use("Agg")
    from setpiece.schema import CornerRecord
    from setpiece.viz.corner_plot import save_corner_plot

    rec = CornerRecord.load(a.record)
    p = save_corner_plot(rec, a.out, true_side=a.true_side)
    print(f"wrote {p}")
    return 0


def _cmd_animate(a) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import pandas as pd

    from setpiece.viz.radar import animate_tracks

    tracks = pd.read_parquet(a.tracks)
    p = animate_tracks(tracks, a.out, fps=a.fps, trail_seconds=a.trail)
    print(f"wrote {p}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m setpiece.cli", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("index-template", help="write a header-only corners index CSV")
    s.add_argument("path")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(func=_cmd_index_template)

    s = sub.add_parser("check-index", help="validate a corners index CSV")
    s.add_argument("path")
    s.set_defaults(func=_cmd_check_index)

    s = sub.add_parser("plot-corner", help="render a CornerRecord JSON to an image")
    s.add_argument("record")
    s.add_argument("out")
    s.add_argument("--true-side", action="store_true", help="un-mirror to the real corner side")
    s.set_defaults(func=_cmd_plot_corner)

    s = sub.add_parser("animate", help="animate a tracks parquet as a 2D radar")
    s.add_argument("tracks")
    s.add_argument("out")
    s.add_argument("--fps", type=int, default=25)
    s.add_argument("--trail", type=float, default=1.0, help="ball trail length in seconds")
    s.set_defaults(func=_cmd_animate)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
