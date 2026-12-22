"""Compare two or more detection runs on the same frames (e.g. CenterPoint vs LION).

    python3 compare.py out/dets_s10.jsonl out/lion_s10.jsonl --names CenterPoint LION
    python3 compare.py out/pillar_s10.jsonl out/dets_s10.jsonl out/lion_s10.jsonl \
        --names CP-Pillars CP-Voxel LION
    ... --video out/compare.mp4          # one column per model: front camera over bird's-eye view
    ... --frames 2800,3122               # the same layout as JPGs in out/compare_frames/

Prints / saves (next to the last file; *_vs_<first name>.json for two runs, else compare_<names>.json):
  * per-class box counts and temporal consistency for each model (from summarize.py logic)
  * cross-model agreement: share of model A's boxes (score >= 0.5) that model B also has
    (same class, centre within 1.5 m, B score >= 0.3), for every ordered pair.
"""
import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np

from render import CamSync, render_bev, render_cam
from summarize import main as summarize

CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle",
           "pedestrian", "traffic_cone"]


def agreement(ra, rb, hi=0.5, lo=0.3, m=1.5):
    hit = defaultdict(lambda: [0, 0])
    for a, b in zip(ra, rb):
        assert a["frame"] == b["frame"]
        B = [x for x in b["dets"] if x["score"] >= lo]
        bc = np.array([x["center"][:2] for x in B]).reshape(-1, 2)
        bl = np.array([x["label"] for x in B])
        for x in a["dets"]:
            if x["score"] < hi:
                continue
            ok = len(B) > 0 and bool(((bl == x["label"]) & (np.linalg.norm(bc - x["center"][:2], axis=1) < m)).any())
            hit[x["label"]][0] += ok
            hit[x["label"]][1] += 1
    tot = np.array(list(hit.values())).reshape(-1, 2).sum(0)
    out = {"all": round(tot[0] / max(tot[1], 1), 3)}
    out.update({c: f"{hit[c][0] / hit[c][1]:.3f} (n={hit[c][1]})" for c in CLASSES if hit[c][1]})
    return out


def video(runs, names, path, thr, step=1, fps=10, ground_z=-1.75, cam="front_mid"):
    """runs: list (one per model) of per-frame records, frame-aligned."""
    sync = CamSync()
    vw = None
    for i, recs in enumerate(list(zip(*runs))[::step]):
        assert len({r["frame"] for r in recs}) == 1, [r["frame"] for r in recs]
        cols = []
        for r, name in zip(recs, names):
            cam_img = render_cam(cam, r["frame"], r["dets"], thr, sync)
            bev = render_bev(r["frame"], r["dets"], thr, ground_z)
            n = sum(x["score"] >= thr for x in r["dets"])
            cv2.putText(cam_img, f"{name}: {n} boxes >= {thr}, {r['infer_ms']:.0f} ms", (8, cam_img.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cols.append(np.vstack([cam_img, bev]))
        sep = np.full((cols[0].shape[0], 4, 3), 255, np.uint8)
        im = np.hstack([x for c in cols for x in (c, sep)][:-1])
        for col, th in (((0, 0, 0), 5), ((255, 255, 255), 2)):  # outlined so it reads on bright sky
            cv2.putText(im, f"scan {recs[0]['frame']}", (im.shape[1] // 2 - 50, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, col, th, cv2.LINE_AA)
        if vw is None:
            vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (im.shape[1], im.shape[0]))
        vw.write(im)
        if i % 300 == 0:
            print("video frame", i, flush=True)
    vw.release()
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="detection .jsonl files (2 or more)")
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--frames", default=None, help="comma list: write side-by-side JPGs for these scans")
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--cam", default="front_mid", help="camera shown above the bird's-eye view")
    a = ap.parse_args()
    names = a.names or [chr(ord("A") + i) for i in range(len(a.runs))]
    assert len(names) == len(a.runs) >= 2
    runs = [[json.loads(l) for l in open(p)] for p in a.runs]
    common = set.intersection(*({r["frame"] for r in rr} for rr in runs))
    runs = [sorted((r for r in rr if r["frame"] in common), key=lambda r: r["frame"]) for rr in runs]
    outdir = os.path.dirname(os.path.abspath(a.runs[-1]))

    if a.video or a.frames:
        if a.frames:
            want = {int(x) for x in a.frames.split(",")}
            od = os.path.join(outdir, "compare_frames")
            os.makedirs(od, exist_ok=True)
            for recs in zip(*runs):
                if recs[0]["frame"] not in want:
                    continue
                p = os.path.join(od, f"{'_'.join(names)}_{recs[0]['frame']:06d}.mp4")
                video([[r] for r in recs], names, p, a.thr, cam=a.cam)
                cap = cv2.VideoCapture(p)
                ok, im = cap.read()
                cap.release()
                os.remove(p)
                cv2.imwrite(p.replace(".mp4", ".jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
                print("wrote", p.replace(".mp4", ".jpg"))
        if a.video:
            video(runs, names, a.video, a.thr, cam=a.cam)
        return

    res = {"frames": len(common)}
    import contextlib
    import io
    for path, name in zip(a.runs, names):
        with contextlib.redirect_stdout(io.StringIO()):
            summarize(path)
        res[name] = json.load(open(os.path.splitext(path)[0] + "_summary.json"))
    ag = {}
    for i, x in enumerate(names):
        for j, y in enumerate(names):
            if i != j:
                ag[(x, y)] = res[f"{x} boxes also found by {y}"] = agreement(runs[i], runs[j])
    if len(names) == 2:
        out = os.path.splitext(a.runs[1])[0] + f"_vs_{names[0]}.json"
    else:
        out = os.path.join(outdir, f"compare_{'_'.join(names)}.json")
    json.dump(res, open(out, "w"), indent=1)

    S = [res[n] for n in names]
    w = 20
    print(f"\n{'':24s}" + "".join(f"{n:>{w}s}" for n in names))
    print(f"{'network ms (mean)':24s}" + "".join(f"{s['network_ms']['mean']:>{w}}" for s in S))
    for t in ("0.3", "0.5"):
        print(f"{'boxes/frame @' + t:24s}" + "".join(f"{s['boxes_per_frame@' + t]:>{w}}" for s in S))
    print(f"{'consistency @0.5 all':24s}" + "".join(f"{s['temporal_consistency@0.5']['all']:>{w}}" for s in S))
    for y in names:
        print(f"{'confirmed by ' + y:24s}" + "".join(f"{(ag[(x, y)]['all'] if x != y else '-'):>{w}}" for x in names))
    print("\nper class @0.5: count | temporal consistency")
    for c in CLASSES:
        cells = []
        for s in S:
            n = s["class_counts@0.5"].get(c, 0)
            tc = s["temporal_consistency@0.5"].get(c, "-").split(" ")[0]
            cells.append(f"{n:7d} | {tc:>5}")
        print(f"{c:24s}" + "".join(f"{x:>{w}s}" for x in cells))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
