"""Causal temporal confirmation for low-score vehicle boxes (no retraining, runs online).

    python3 postfilter.py out/cp_pillar_s10.jsonl --lo 0.15 --hi 0.3 --out out/cp_pillar_s10_tf.jsonl

Vehicle boxes (car / truck / bus / trailer / construction vehicle):
    score >= hi            kept
    lo <= score < hi       kept only if a vehicle box (score >= lo) sat at the same world position
                           (moved back by the box's own velocity) in >= `need` of the previous `k`
                           records - i.e. it persists, which noise rarely does
    score < lo             dropped
Other classes pass through unchanged (when kept, filtered scores are lifted to `hi` so a downstream
consumer using threshold `hi` sees them). Uses only past records, so it adds no latency.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.environ.get("REC_DIR", os.path.join(os.path.dirname(HERE), "20261125_125612"))
VEH = {"car", "truck", "bus", "trailer", "construction_vehicle"}


def run(recs, P, lo, hi, k=3, need=2, gate=1.5):
    hist = []  # per previous record: (ros_ns, array of world xy of vehicle boxes >= lo)
    out = []
    for r in recs:
        T = P[r["frame"]]
        kept, cur = [], []
        for b in r["dets"]:
            if b["label"] not in VEH:
                kept.append(b)
                continue
            if b["score"] < lo:
                continue
            w = T[:2, :2] @ np.array(b["center"][:2]) + T[:2, 3]
            cur.append(w)
            if b["score"] >= hi:
                kept.append(b)
                continue
            v = T[:2, :2] @ np.array(b["vel"])
            sup = 0
            for t, xy in hist[-k:]:
                if len(xy):
                    p = w - v * (r["ros_ns"] - t) * 1e-9
                    sup += bool((np.linalg.norm(xy - p, axis=1) < gate + 0.1 * np.linalg.norm(v)).any())
            if sup >= need:
                kept.append(dict(b, score=max(b["score"], hi), raw_score=b["score"]))
        hist.append((r["ros_ns"], np.array(cur).reshape(-1, 2)))
        out.append(dict(r, dets=kept))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--lo", type=float, default=0.15)
    ap.add_argument("--hi", type=float, default=0.3)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--need", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = np.load(os.path.join(REC, "hdmap_labeling", "output", "poses.npz"))["poses"]
    recs = sorted(map(json.loads, open(a.run)), key=lambda r: r["frame"])
    out = run(recs, P, a.lo, a.hi, a.k, a.need)
    with open(a.out, "w") as f:
        for r in out:
            if "model" in r:
                r["model"] = f"{r['model']} +temporal {a.lo:g}/{a.hi:g}"
            f.write(json.dumps(r) + "\n")
    n0 = sum(sum(b["score"] >= a.hi for b in r["dets"] if b["label"] in VEH) for r in recs)
    n1 = sum(sum(b["label"] in VEH for b in r["dets"]) for r in out)
    print(f"vehicle boxes >= {a.hi}: {n0} before, {n1} after (+{n1 - n0} confirmed low-score boxes) -> {a.out}")


if __name__ == "__main__":
    main()
