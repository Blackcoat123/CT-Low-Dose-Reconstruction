"""Compare two `evaluate_heldout.py` result CSVs against each other and the baseline.

Every number is printed next to the identity baseline -- the score of returning
the source image unchanged -- because on this task the absolute PSNR is
dominated by how noisy the source already was, not by what the model did.  The
v1 checkpoint reads 43.7 dB overall, but 41.1 dB of that is available by doing
nothing, and above roughly 63% source dose the model scores *below* doing
nothing.  A comparison that omits the baseline hides both facts.

    python compare_runs.py --baseline OLD.csv --candidate NEW.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from typing import Dict, List

import numpy as np

FIELDS = ("psnr", "ssim", "psnr_identity", "ssim_identity")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--protocol", default="manifold")
    parser.add_argument("--baseline_name", default="v1")
    parser.add_argument("--candidate_name", default="v2")
    return parser.parse_args()


def aggregate(path: str, protocol: str) -> Dict[tuple, Dict[str, float]]:
    with open(path) as handle:
        rows = [r for r in csv.DictReader(handle) if r["protocol"] == protocol]
    if not rows:
        raise SystemExit(f"No rows with protocol={protocol!r} in {path}")
    grouped: Dict[tuple, List[Dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["anatomy"], int(row["source_dose"]),
                 int(row.get("target_dose", 100)))].append(row)
    return {
        group: {f: float(np.mean([float(r[f]) for r in items])) for f in FIELDS}
        for group, items in grouped.items()
    }


def main() -> None:
    args = parse_args()
    old = aggregate(args.baseline, args.protocol)
    new = aggregate(args.candidate, args.protocol)
    shared = sorted(set(old) & set(new))
    if not shared:
        raise SystemExit("The two CSVs share no (anatomy, source, target) groups.")

    old_tag, new_tag = args.baseline_name, args.candidate_name
    line = "=" * 92
    print(f"{line}\n  {new_tag} vs {old_tag}   protocol={args.protocol}   "
          f"({len(shared)} groups)\n{line}")
    print(f"{'anat':>8} {'src->tgt':>9} {'identity':>9} {old_tag:>8} {new_tag:>8} "
          f"{'delta':>8}  | {'id SSIM':>8} {old_tag + ' SSIM':>9} "
          f"{new_tag + ' SSIM':>9} {'delta':>8}")

    def emit(label: str, tag: str, groups: List[tuple]) -> None:
        mean = {f: np.mean([src[g][f] for g in groups])
                for f, src in zip(FIELDS, (old, old, old, old))}
        candidate = {f: np.mean([new[g][f] for g in groups]) for f in ("psnr", "ssim")}
        print(f"{label:>8} {tag:>9} {mean['psnr_identity']:9.2f} {mean['psnr']:8.2f} "
              f"{candidate['psnr']:8.2f} {candidate['psnr'] - mean['psnr']:+8.2f}  | "
              f"{mean['ssim_identity']:8.4f} {mean['ssim']:9.4f} "
              f"{candidate['ssim']:9.4f} {candidate['ssim'] - mean['ssim']:+8.4f}")

    for anatomy in sorted({g[0] for g in shared}):
        print("-" * 92)
        subset = [g for g in shared if g[0] == anatomy]
        for group in subset:
            emit(group[0], f"{group[1]}->{group[2]}", [group])
        emit(anatomy, "MEAN", subset)

    print("=" * 92)
    emit("OVERALL", "", shared)
    identity = np.mean([old[g]["psnr_identity"] for g in shared])
    identity_ssim = np.mean([old[g]["ssim_identity"] for g in shared])
    for tag, source in ((old_tag, old), (new_tag, new)):
        print(f"  {tag:>4} gain over identity: "
              f"{np.mean([source[g]['psnr'] for g in shared]) - identity:+.2f} dB / "
              f"{np.mean([source[g]['ssim'] for g in shared]) - identity_ssim:+.4f} SSIM")
    hurt = [g for g in shared if new[g]["psnr"] < old[g]["psnr_identity"]]
    print(f"  {new_tag} scores below identity on {len(hurt)} group(s)"
          + (f": {[(g[0], f'{g[1]}->{g[2]}') for g in hurt]}" if hurt else " -- none."))


if __name__ == "__main__":
    main()
