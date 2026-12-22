"""Recall vs precision over score thresholds, from a cam_ref.py evaluation (models are scored at
matched precision instead of one fixed threshold, since fine-tuning changes score calibration).

    python3 threshold_sweep.py out/ft/cv/cam_eval.json [--thr 0.2 0.3 0.4 0.5 0.6]

recall    = share of camera vehicles (zones below) covered by a model vehicle box >= thr
precision = share of model vehicle boxes >= thr (in intersection zones, fully inside a camera image)
            that overlap a YOLO vehicle box (cam_ref.camera_confirm; a lower bound - far / occluded
            vehicles YOLO misses count as unconfirmed)
"""
import argparse
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

GROUPS = {
    "4-way oncoming (far/in)": lambda o: o["kind"] == "4-way" and o["zone"] == "far/in",
    "4-way across, leaving (far/out)": lambda o: o["kind"] == "4-way" and o["zone"] == "far/out",
    "4-way cross street (left/right)": lambda o: o["kind"] == "4-way" and o["zone"].split("/")[0] in ("left", "right")
    and not o["zone"].endswith("curb"),
    "T-junction travel lanes": lambda o: o["kind"] == "T" and not o["zone"].endswith("curb"),
    "travel lanes 35-50 m": lambda o: not o["zone"].endswith("curb") and o["zone"] != "inside" and 35 <= o["range"] < 50,
    "travel lanes 50 m+": lambda o: not o["zone"].endswith("curb") and o["zone"] != "inside" and o["range"] >= 50,
    "all travel lanes + inside": lambda o: not o["zone"].endswith("curb"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cam_eval")
    ap.add_argument("--thr", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5, 0.6])
    ap.add_argument("--no-precision", action="store_true", help="skip the (slower) camera-confirm sweep")
    a = ap.parse_args()
    d = json.load(open(a.cam_eval))
    names = list(d["runs"])
    objs = d["objects"]
    res = {"recall": {}, "precision": {}}
    print(f"{len(objs)} camera vehicle-frames; cells = recall at score threshold {a.thr}")
    for g, f in GROUPS.items():
        sel = [o for o in objs if f(o)]
        print(f"\n{g} (n={len(sel)})")
        for n in names:
            row = [sum(o["best_score"][n] >= t for o in sel) / max(len(sel), 1) for t in a.thr]
            res["recall"].setdefault(g, {})[n] = row
            print(f"  {n:12s}" + "".join(f"{x:8.1%}" for x in row))
    if not a.no_precision:
        from cam_ref import camera_confirm, intersections, load_poses
        def find(p):  # run files may have moved together with the evaluation json
            q = os.path.join(HERE, p)
            return q if os.path.exists(q) else os.path.join(os.path.dirname(os.path.abspath(a.cam_eval)), os.path.basename(p))
        runs = [{r["frame"]: r for r in map(json.loads, open(find(p)))} for p in d["runs"].values()]
        frames = set.intersection(*(set(r) for r in runs))
        yolo = {}
        for r in map(json.loads, open(os.path.join(HERE, "out", "cam_ref", "yolo2d.jsonl"))):
            if r["frame"] in frames:
                yolo[(r["frame"], r["cam"])] = r["boxes"]
        P, inters = intersections()
        print("\nprecision (camera-confirmed share of model vehicle boxes), all ranges | 35 m+")
        for t in a.thr:
            conf = camera_confirm(runs, names, yolo, P, inters, t)
            cells = []
            for n in names:
                c = conf[n]
                tot = [sum(c[r][i] for r in c) for i in (0, 1)]
                far = [sum(c[r][i] for r in ("35-50m", "50m+") if r in c) for i in (0, 1)]
                res["precision"].setdefault(n, {})[str(t)] = dict(all=tot, far=far)
                cells.append(f"{tot[0] / max(tot[1], 1):6.1%} {far[0] / max(far[1], 1):6.1%} n={tot[1]:<5d}")
            print(f"  thr {t:.1f}  " + "  ".join(f"{n}: {c}" for n, c in zip(names, cells)))
    out = os.path.splitext(a.cam_eval)[0] + "_sweep.json"
    json.dump(res, open(out, "w"), indent=1)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
