"""
Experiment: TrackNet eval modes, speed vs accuracy (run on a Kaggle GPU).

Question: is `--eval_mode nonoverlap` accurate enough compared to the default
`weight`, and how much faster is it?

How it works:
  1. Run predict.py on every labelled test video, once per config in CONFIGS.
  2. Time each run.
  3. Compare each prediction CSV with the corrected labels, using the same rules
     as TrackNet's own test.py (TP / TN / FP1 / FP2 / FN).
  4. Save per-video and summary tables in OUTPUT_DIR.

Runs one video at a time on one GPU on purpose: running in parallel would make
the runs slow each other down, and the timings would not be fair.
"""

import os
import sys
import json
import time
import subprocess

import pandas as pd

# ── Settings: the only part to change between Kaggle and a local test ──────────
TRACKNET_REPO = "/kaggle/input/datasets/saksham252004/kaggle-tracknet/TrackNetV3"
DATA_DIR = "/kaggle/input/datasets/saksham252004/tracknet-test-videos-with-ground-truth/data"
# Uploaded as its own Kaggle dataset. Copy the exact path from the notebook's Input panel.
LABEL_DIR = "/kaggle/input/datasets/saksham252004/human-verified-ground-truth/corrected_test_label"  # matchX/corrected_csv/<rally>_ball.csv
OUTPUT_DIR = "/kaggle/working/eval_modes"                         # Kaggle inputs are read-only; write here only

PYTHON = sys.executable      # Kaggle's own Python (TrackNet's venv isn't uploaded)
BATCH_SIZE = 8               # same as configs.yaml, so results match the real pipeline
TOLERANCE_PX = 10            # test.py uses 4 px at 512x288; videos are 1280x720 (2.5x) -> 10 px
GPU_ID = "0"

# name -> extra predict.py arguments. Add a row to test another setting.
# --large_video was dropped after the first run: about 2x slower (183s vs 92s on match1/1_05_02)
# with no accuracy gain, and it's only needed for clips too long to fit in memory.
CONFIGS = {
    "weight":     ["--eval_mode", "weight"],
    "nonoverlap": ["--eval_mode", "nonoverlap"],
}

# Leave empty to run all test videos, or list a few to try the script first,
# e.g. [("match1", "1_09_06")].
ONLY_VIDEOS = []


# ── Step 1: find the videos ───────────────────────────────────────────────────
def list_test_videos():
    """Return [(match, rally), ...] for every video in DATA_DIR/test, e.g. ("match1", "1_05_02").
    The match is kept because the same rally name exists in more than one match."""
    test_dir = os.path.join(DATA_DIR, "test")
    videos = []
    for match in sorted(os.listdir(test_dir)):
        video_dir = os.path.join(test_dir, match, "video")
        for f in sorted(os.listdir(video_dir)):
            if f.endswith(".mp4"):
                videos.append((match, os.path.splitext(f)[0]))
    if ONLY_VIDEOS:
        videos = [v for v in videos if v in ONLY_VIDEOS]
    return videos


# ── Step 2: run TrackNet ──────────────────────────────────────────────────────
def run_predict(match, rally, config_name, extra_args, show_output=False):
    """Run predict.py on one video. Returns (seconds, error message or None).
    show_output=True lets predict.py print straight to the notebook (its log lines and
    progress bar), so you can watch it. Used for the warm-up."""
    video_path = os.path.join(DATA_DIR, "test", match, "video", f"{rally}.mp4")
    save_dir = os.path.join(OUTPUT_DIR, config_name, match)
    # Each config gets its own median file. If they shared one, the second config
    # would reuse the cached median and look faster than it is.
    median_file = os.path.join(OUTPUT_DIR, config_name, "median", f"{match}_{rally}.npz")

    command = [
        PYTHON, "predict.py",
        "--video_file", video_path,
        "--tracknet_file", "ckpts/TrackNet_best.pt",
        "--inpaintnet_file", "ckpts/InpaintNet_best.pt",
        "--save_dir", save_dir,
        "--batch_size", str(BATCH_SIZE),
        "--median_file", median_file,
        *extra_args,
    ]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": GPU_ID}

    start = time.perf_counter()
    result = subprocess.run(command, cwd=TRACKNET_REPO, env=env,
                            capture_output=not show_output, text=True, check=False)
    seconds = time.perf_counter() - start

    if result.returncode != 0:
        if show_output:   # the error was already printed above
            return seconds, f"predict.py exited with code {result.returncode} (see its output above)"
        return seconds, result.stderr.strip()[-500:]   # the end of stderr holds the real error
    return seconds, None


# ── Step 3: compare with the labels ───────────────────────────────────────────
def count_outcomes(pred_csv, label_csv):
    """Count TP / TN / FP1 / FP2 / FN for one video, with the same rules as TrackNet's test.py."""
    pred = pd.read_csv(pred_csv)
    label = pd.read_csv(label_csv)
    # Match rows by frame number, not by row position, so a missing frame can't shift everything.
    df = label.merge(pred, on="Frame", suffixes=("_true", "_pred"))

    seen_true = df["Visibility_true"] == 1
    seen_pred = df["Visibility_pred"] == 1
    distance = ((df["X_true"] - df["X_pred"]) ** 2 + (df["Y_true"] - df["Y_pred"]) ** 2) ** 0.5
    close = distance <= TOLERANCE_PX
    both_seen = seen_true & seen_pred

    return {
        "TP":  int((seen_true & seen_pred & close).sum()),
        "FP1": int((seen_true & seen_pred & ~close).sum()),   # found it, but in the wrong place
        "FP2": int((~seen_true & seen_pred).sum()),           # "found" a shuttle that isn't there
        "FN":  int((seen_true & ~seen_pred).sum()),           # missed it
        "TN":  int((~seen_true & ~seen_pred).sum()),
        "unmatched_frames": len(label) - len(df),             # should be 0; if not, look into it
        # For RMSE: only frames where BOTH say "visible" (misses are counted by FN instead).
        # Store the sum and the count, not the RMSE itself, so videos can be combined later.
        "sq_dist_sum":  float((distance[both_seen] ** 2).sum()),
        "both_visible": int(both_seen.sum()),
    }


def metrics(c):
    """Accuracy / precision / recall / F1: same formulas as TrackNet's utils/metric.py.
    RMSE (in pixels): how far off TrackNet is when both it and the label see the shuttle."""
    total = c["TP"] + c["TN"] + c["FP1"] + c["FP2"] + c["FN"]
    found = c["TP"] + c["FP1"] + c["FP2"]
    real = c["TP"] + c["FN"]
    precision = c["TP"] / found if found else 0
    recall = c["TP"] / real if real else 0
    return {
        "accuracy":  (c["TP"] + c["TN"]) / total if total else 0,
        "precision": precision,
        "recall":    recall,
        "f1":        2 * precision * recall / (precision + recall) if (precision + recall) else 0,
        "rmse_px":   (c["sq_dist_sum"] / c["both_visible"]) ** 0.5 if c["both_visible"] else 0,
    }


# ── Helpers ───────────────────────────────────────────────────────────────────
def log(msg):
    """Print with the time. flush=True makes the line show up in the notebook right away,
    instead of being held back until the whole script finishes."""
    print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)


def label_path(match, rally):
    return os.path.join(LABEL_DIR, match, "corrected_csv", f"{rally}_ball.csv")


def pred_csv_path(config_name, match, rally):
    return os.path.join(OUTPUT_DIR, config_name, match, f"{rally}_ball.csv")


# ── Main ──────────────────────────────────────────────────────────────────────
# Every row of per_video.csv has these columns, in this order. Rows are saved one at a
# time, so a failed video (no counts) and a good one (no error) must still line up.
COLUMNS = ["config", "match", "rally", "seconds", "error",
           "TP", "TN", "FP1", "FP2", "FN", "unmatched_frames", "sq_dist_sum", "both_visible"]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    per_video_csv = os.path.join(OUTPUT_DIR, "per_video.csv")
    if os.path.exists(per_video_csv):
        os.remove(per_video_csv)   # start fresh, so re-running the cell doesn't add duplicate rows
    videos = list_test_videos()
    # Frame count per video, read from its label file. Used only for the progress/ETA line.
    frames_of = {v: len(pd.read_csv(label_path(*v))) for v in videos}
    frames_per_config = sum(frames_of.values())
    log(f"{len(videos)} videos ({frames_per_config} frames) x {len(CONFIGS)} configs")

    # Warm-up: the very first GPU run is slower (CUDA start-up). Run once and ignore its time.
    log(f"Warm-up run on {videos[0][0]}/{videos[0][1]} (not timed)...")
    first_config = next(iter(CONFIGS.items()))
    _, error = run_predict(*videos[0], *first_config, show_output=True)
    if error:
        # If the warm-up fails, every real run will fail the same way. Stop and show why.
        log(f"Warm-up FAILED, stopping:\n{error}")
        return
    log("Warm-up OK")

    rows = []
    for config_name, extra_args in CONFIGS.items():
        frames_done, config_start = 0, time.perf_counter()
        for i, (match, rally) in enumerate(videos, start=1):
            n_frames = frames_of[(match, rally)]
            seconds, error = run_predict(match, rally, config_name, extra_args)
            row = {"config": config_name, "match": match, "rally": rally, "seconds": round(seconds, 2)}
            frames_done += n_frames

            # Rough time left for this config: time so far per frame x frames still to do.
            elapsed = time.perf_counter() - config_start
            eta_min = elapsed / frames_done * (frames_per_config - frames_done) / 60
            where = f"[{config_name} {i}/{len(videos)}] {match}/{rally} ({n_frames} frames) {seconds:6.1f}s"

            if error:
                log(f"{where} | FAILED: {error.splitlines()[-1] if error else ''} | ~{eta_min:.0f} min left")
                row["error"] = error
            else:
                row.update(count_outcomes(pred_csv_path(config_name, match, rally), label_path(match, rally)))
                # Per-video accuracy right away: if these are far below ~0.9, stop and check.
                m = metrics(row)
                log(f"{where} | acc {m['accuracy']:.3f} rmse {m['rmse_px']:.1f}px | ~{eta_min:.0f} min left")
            rows.append(row)
            # Save this row right away, so a Kaggle timeout doesn't lose the finished videos.
            pd.DataFrame([row], columns=COLUMNS).to_csv(per_video_csv, mode="a", index=False,
                                                        header=not os.path.exists(per_video_csv))

    per_video = pd.DataFrame(rows, columns=COLUMNS)

    # Summary: add up the counts over all videos first, then compute the metrics once.
    # (Averaging per-video accuracies would give short videos as much weight as long ones.)
    summary = {}
    ok = per_video[per_video["error"].isna()]   # failed videos are left out of the summary
    for config_name, group in ok.groupby("config"):
        outcome_cols = ["TP", "TN", "FP1", "FP2", "FN"]
        counts = group[outcome_cols + ["sq_dist_sum", "both_visible"]].sum().to_dict()
        frames = sum(counts[k] for k in outcome_cols)
        seconds = group["seconds"].sum()
        summary[config_name] = {
            **{k: round(v, 4) for k, v in metrics(counts).items()},
            "total_seconds": round(seconds, 1),
            "frames_per_second": round(frames / seconds, 1),
            "videos": len(group),
            **{k: int(counts[k]) for k in outcome_cols},
        }

    with open(os.path.join(OUTPUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(pd.DataFrame(summary).T.to_string())


if __name__ == "__main__":
    main()
