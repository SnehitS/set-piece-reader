"""Playbook CLI.

    python -m setpiece.playbook.cli build <corners_dir> <out_dir> [--k N] [--method ward|gmm]
"""

from __future__ import annotations

import argparse

from setpiece.playbook.report import build_playbook


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m setpiece.playbook.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="cluster corners into routines and write the playbook")
    b.add_argument("corners_dir")
    b.add_argument("out_dir")
    b.add_argument("--k", type=int, default=None, help="number of routines (default: silhouette)")
    b.add_argument("--method", choices=["ward", "gmm"], default="ward")
    b.add_argument("--min-size", type=int, default=5, help="minimum routine size when picking k")
    b.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if args.cmd == "build":
        pb = build_playbook(args.corners_dir, args.out_dir, k=args.k, method=args.method,
                            min_cluster_size=args.min_size, seed=args.seed)
        print(f"{pb.clusters.k} routines from {len(pb.clusters.corner_ids)} corners")
        for d in pb.routines:
            print(f"  {d['routine_id']}  {d['count']:4d}  {d['name']}")
        print(f"wrote {pb.index_md} and {pb.index_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
