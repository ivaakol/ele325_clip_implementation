"""
runs full sweep of experiments and outputs to individual directories
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

from config import CFG
from train import train


CELLS = [
    ("rigid",   False, "rigid_clean"),
    ("rigid",   True,  "rigid_poisoned"),
    ("plastic", False, "plastic_clean"),
    ("plastic", True,  "plastic_poisoned"),
]


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42],
                   help="One or more seeds; each cell runs once per seed.")
    p.add_argument("--only", type=str, default=None,
                   help="Restrict to one cell (e.g. plastic_poisoned).")
    p.add_argument("--resume", action="store_true",
                   help="Resume interrupted runs if last.pt exists.")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip runs whose final_results.json already exists.")
    return p.parse_args()


def main():
    args = _parse_args()
    all_results = []

    for seed in args.seeds:
        for strategy, poisoned, tag in CELLS:
            if args.only and args.only != tag:
                continue

            # Set class-level flags for this cell.
            CFG.update(strategy=strategy, poisoned=poisoned, seed=seed,
                       run_name="")

            final_path = Path(CFG.experiment_dir) / "final_results.json"
            if args.skip_existing and final_path.exists():
                print(f"\n[SKIP] {CFG.experiment_tag} already complete.")
                with open(final_path) as f:
                    all_results.append(json.load(f))
                continue

            print(f"\n\n{'#' * 66}")
            print(f"#  STARTING RUN: {CFG.experiment_tag}")
            print(f"{'#' * 66}")

            try:
                result = train(resume=args.resume)
                all_results.append(result)
            except KeyboardInterrupt:
                print("\n\n[INTERRUPTED] Exiting cleanly.")
                sys.exit(130)
            except Exception as e:
                print(f"\n[ERROR] Run {CFG.experiment_tag} failed: {e}")
                raise

    Path("./experiments").mkdir(exist_ok=True)
    summary_path = "./experiments/sweep_summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n\nSweep complete. Aggregated summary: {summary_path}")
    print(f"Total runs: {len(all_results)}")


if __name__ == "__main__":
    main()
