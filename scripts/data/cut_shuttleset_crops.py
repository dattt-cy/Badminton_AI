"""Cut the 16-frame hitter crops of ShuttleSet strokes that the RGB encoder (MATE) trains on (resumable).

Uses the crop protocol of evaluate_kap_full_shuttleset_test.make_cache for every event of the
feature file, so train, validation and test clips are cut the same way.

    python scripts/data/cut_shuttleset_crops.py --workers 4
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "src")]

_pose = None


def cut(job: tuple[dict, str]) -> str | None:
    """Return None on success, otherwise the reason this clip failed."""
    global _pose
    from scripts.evaluation.evaluate_kap_full_shuttleset_test import make_cache
    if _pose is None:
        import cv2
        import torch
        from ultralytics import YOLO
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        _pose = YOLO(str(REPO_ROOT / "models/checkpoints/pose/yolov8n-pose.pt"))
    row, target = job
    item = SimpleNamespace(sample_id=row["sample_id"], video_path=Path(row["video_path"]), start=int(row["start_frame"]),
                           end=int(row["end_frame"]), hit=int(row["hit_frame"]), player_side=row["player_side"])
    try:
        make_cache(item, Path(target), _pose)
    except Exception as error:  # one unreadable clip must not stop the other 29 thousand
        return f"{row['sample_id']}: {type(error).__name__}: {error}"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=REPO_ROOT / "work_dirs/context_window_pilot/features_w15_30.npz")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data/manifests/shuttleset_rgb.csv")
    parser.add_argument("--output", type=Path, default=Path(r"C:\Users\ADMIN\Downloads\AI_Classifier_cache\shuttleset_v3_full\frames_16"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sample", type=int, default=0, help="Cut only this many evenly spaced events, to test the protocol.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = {row["sample_id"]: row for row in csv.DictReader(handle)}
    ids = [str(x) for x in np.load(args.features)["sample_id"]]
    if args.sample:
        ids = ids[::len(ids) // args.sample][:args.sample]
    jobs = [(rows[i], str(args.output / f"{i}.npy")) for i in ids if not (args.output / f"{i}.npy").exists()]
    print(f"[crops] events={len(ids)} to_cut={len(jobs)}", flush=True)
    started, failures = time.time(), []
    with ProcessPoolExecutor(args.workers) as pool:
        for done, failure in enumerate(pool.map(cut, jobs, chunksize=8), 1):
            if failure:
                failures.append(failure)
                print(f"[fail] {failure}", flush=True)
            if done % 500 == 0 or done == len(jobs):
                print(f"[crops] {done}/{len(jobs)} {done / (time.time() - started):.1f}/s failed={len(failures)}", flush=True)
    print(f"[done] failed={len(failures)}", flush=True)


if __name__ == "__main__":
    main()
