"""Label-free check of predicted pedestrian velocity against how far the boxes really move.

    python3 velocity_check.py out/pillar_s10.jsonl out/dets_s10.jsonl out/lion_s10.jsonl \
        --names CP-Pillars CP-Voxel LION

Pedestrian boxes (score >= 0.5) are matched to the nearest same-class box `--gap` records earlier
(0.5 s with --step 2 runs at 20 Hz) in the world frame; the matched displacement / dt is the
"observed" speed. Reports, per model: how often truly static people (observed < 0.4 m/s) are
called moving (predicted > 1 m/s), how often truly walking people (observed > 0.9 m/s) are, and
the correlation between predicted and observed speed.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.environ.get("REC_DIR", os.path.join(os.path.dirname(HERE), "20261125_125612"))


def check(path, P, gap, label="pedestrian", thr=0.5):
    def world(f, c):
        return (P[f][:3, :3] @ np.asarray(c, float) + P[f][:3, 3])[:2]

    R = [json.loads(l) for l in open(path)]
    pred, obs = [], []
    for a, b in zip(R[:-gap], R[gap:]):
        dt = (b["ros_ns"] - a["ros_ns"]) * 1e-9
        A = [world(a["frame"], x["center"]) for x in a["dets"] if x["label"] == label and x["score"] >= thr]
        if not A:
            continue
        for y in b["dets"]:
            if y["label"] != label or y["score"] < thr:
                continue
            d = np.linalg.norm(np.array(A) - world(b["frame"], y["center"]), axis=1)
            j = int(np.argmin(d))
            if d[j] < 3.0 * dt + 0.5:
                pred.append(np.linalg.norm(P[b["frame"]][:2, :2] @ np.array(y["vel"])))
                obs.append(d[j] / dt)
    pred, obs = np.array(pred), np.array(obs)
    st, mv = obs < 0.4, obs > 0.9
    return dict(n=len(pred),
                static_called_moving=round(float(np.mean(pred[st] > 1)), 3),
                static_pred_median=round(float(np.median(pred[st])), 2),
                walking_called_moving=round(float(np.mean(pred[mv] > 1)), 3),
                walking_pred_median=round(float(np.median(pred[mv])), 2),
                walking_obs_median=round(float(np.median(obs[mv])), 2),
                corr=round(float(np.corrcoef(pred, obs)[0, 1]), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--gap", type=int, default=5, help="records between the two boxes (5 = 0.5 s at --step 2)")
    a = ap.parse_args()
    P = np.load(os.path.join(REC, "hdmap_labeling", "output", "poses.npz"))["poses"]
    names = a.names or a.runs
    for path, name in zip(a.runs, names):
        r = check(path, P, a.gap)
        print(f"{name:14s} n={r['n']:5d} | static: called moving {r['static_called_moving']:.0%} "
              f"(pred median {r['static_pred_median']:.2f} m/s) | walking: called moving "
              f"{r['walking_called_moving']:.0%} (pred {r['walking_pred_median']:.2f} vs observed "
              f"{r['walking_obs_median']:.2f} m/s) | corr {r['corr']:.2f}")


if __name__ == "__main__":
    main()
