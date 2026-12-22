"""Label-free summary of a detection run: counts, scores, range, speed, runtime and temporal
consistency (does a confident box re-appear in the previous processed frame, same class, within
1.5 m after compensating ego motion with the loop-closed poses?).

    python3 summarize.py out/dets_s10.jsonl
"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.environ.get("REC_DIR", os.path.join(os.path.dirname(HERE), "20261125_125612"))
POSES = np.load(os.path.join(REC, "hdmap_labeling", "output", "poses.npz"))["poses"]


def world_xy(frame, centers):
    P = POSES[frame]
    c = np.asarray(centers, float).reshape(-1, 3)
    return (c @ P[:3, :3].T + P[:3, 3])[:, :2]


def main(path, thr_list=(0.3, 0.5), match_m=1.5):
    recs = [json.loads(l) for l in open(path)]
    out = {"file": path, "frames": len(recs), "sweeps": recs[0]["sweeps"]}
    ms = np.array([r["infer_ms"] for r in recs[1:]])
    out["network_ms"] = dict(mean=round(float(ms.mean()), 1), p50=round(float(np.median(ms)), 1),
                             p95=round(float(np.percentile(ms, 95)), 1))
    out["points_per_frame_mean"] = int(np.mean([r["n_points"] for r in recs]))
    all_d = [(r["frame"], b) for r in recs for b in r["dets"]]
    classes = sorted({b["label"] for _, b in all_d})
    for thr in thr_list:
        c = Counter(b["label"] for _, b in all_d if b["score"] >= thr)
        out[f"boxes_per_frame@{thr}"] = round(sum(c.values()) / len(recs), 2)
        out[f"class_counts@{thr}"] = dict(c.most_common())
    # range / speed distribution at 0.5
    rng = defaultdict(Counter)
    moving = Counter()
    for _, b in all_d:
        if b["score"] < 0.5:
            continue
        r = np.hypot(*b["center"][:2])
        rng[b["label"]]["0-20m" if r < 20 else "20-40m" if r < 40 else "40m+"] += 1
        if np.hypot(*b["vel"]) > 1.0:
            moving[b["label"]] += 1
    out["range_split@0.5"] = {k: dict(v) for k, v in rng.items()}
    out["moving(>1m/s)@0.5"] = dict(moving.most_common())

    # temporal consistency
    cons = defaultdict(lambda: [0, 0])
    for prev, cur in zip(recs[:-1], recs[1:]):
        P = [b for b in prev["dets"] if b["score"] >= 0.3]
        if not P:
            pw = np.zeros((0, 2))
        else:
            pw = world_xy(prev["frame"], [b["center"] for b in P])
            # move moving objects forward by their velocity (world frame) over the frame gap
            dt = (cur["ros_ns"] - prev["ros_ns"]) * 1e-9
            R = POSES[prev["frame"]][:2, :2]
            pw = pw + dt * (np.array([b["vel"] for b in P]) @ R.T)
        pl = np.array([b["label"] for b in P])
        for b in cur["dets"]:
            if b["score"] < 0.5:
                continue
            cw = world_xy(cur["frame"], [b["center"]])[0]
            ok = len(P) > 0 and bool(((pl == b["label"]) & (np.linalg.norm(pw - cw, axis=1) < match_m)).any())
            cons[b["label"]][0] += ok
            cons[b["label"]][1] += 1
    tot = np.array(list(cons.values())).sum(0)
    out["temporal_consistency@0.5"] = dict(
        all=round(tot[0] / max(tot[1], 1), 3),
        **{k: f"{v[0] / v[1]:.3f} (n={v[1]})" for k, v in sorted(cons.items(), key=lambda kv: -kv[1][1])})

    # score histogram per class
    out["score_quantiles(p50,p90)"] = {
        c: [round(float(np.percentile([b["score"] for _, b in all_d if b["label"] == c], q)), 2) for q in (50, 90)]
        for c in classes}
    js = os.path.splitext(path)[0] + "_summary.json"
    json.dump(out, open(js, "w"), indent=1)
    print(json.dumps(out, indent=1))
    print("wrote", js)


if __name__ == "__main__":
    main(sys.argv[1])
