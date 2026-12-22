"""Picture grid for a manual audit of far vehicle boxes the camera check could not confirm.

    python3 audit_far.py out/ft/cv/P-tuned.jsonl --thr 0.4 --out out/ft/cv/audit_P-tuned.jpg

Takes every vehicle box >= --thr, >= --min-range m away, in an intersection zone, fully inside a
camera image, with no YOLO vehicle box on it (IoU < 0.2) - the "unconfirmed" boxes of cam_ref.py.
Keeps one view per distinct spot (world xy within 5 m) so one long-waiting car cannot fill the
sample, picks --n spots at random and tiles a camera crop of each (red = the projected box).
"""
import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cam_ref import VEH, C, CamSync, intersections, project_box  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--min-range", type=float, default=50.0)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run = {r["frame"]: r for r in map(json.loads, open(a.run))}
    yolo = {}
    for r in map(json.loads, open(os.path.join(HERE, "out", "cam_ref", "yolo2d.jsonl"))):
        if r["frame"] in run:
            yolo[(r["frame"], r["cam"])] = r["boxes"]
    P, inters = intersections()
    sync, cal = CamSync(), C.calib()
    items, n_views = [], 0
    for (k, cam), b2 in sorted(yolo.items()):
        its = [I for I in inters if k in I.frames]
        if not its:
            continue
        I = min(its, key=lambda I: np.linalg.norm(P[k][:2, 3] - I.c))
        yb = np.array([b["xyxy"] for b in b2]).reshape(-1, 4)
        for b in run[k]["dets"]:
            rng = float(np.hypot(*b["center"][:2]))
            if b["label"] not in VEH or b["score"] < a.thr or rng < a.min_range:
                continue
            w = P[k][:2, :2] @ np.array(b["center"][:2]) + P[k][:2, 3]
            if I.zone(w) is None:
                continue
            r = project_box(b, cam, k, sync, cal)
            if r is None:
                continue
            n_views += 1
            ix = np.clip(np.minimum(yb[:, 2], r[2]) - np.maximum(yb[:, 0], r[0]), 0, None)
            iy = np.clip(np.minimum(yb[:, 3], r[3]) - np.maximum(yb[:, 1], r[1]), 0, None)
            inter = ix * iy
            area = (r[2] - r[0]) * (r[3] - r[1]) + (yb[:, 2] - yb[:, 0]) * (yb[:, 3] - yb[:, 1]) - inter
            if not (len(yb) and (inter / np.maximum(area, 1e-6)).max() >= 0.2):
                items.append((k, cam, r, b, rng, I.zone(w), w))
    random.seed(a.seed)
    random.shuffle(items)
    spots, sel = [], []
    for it in items:
        if any(np.linalg.norm(it[6] - s) < 5 for s in spots):
            continue
        spots.append(it[6])
        sel.append(it)
    print(f"{n_views} far box-views, {len(items)} unconfirmed, {len(spots)} distinct unconfirmed spots")
    sel = sel[:a.n]
    tiles = []
    for i, (k, cam, r, b, rng, z, _) in enumerate(sel):
        img = cv2.imread(sync.image_for(cam, k)[0])
        x0, y0, x1, y1 = map(int, r)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        h = max(80, int(3 * max(x1 - x0, y1 - y0)))
        X0, Y0 = max(0, cx - h), max(0, cy - h)
        crop = img[Y0:cy + h, X0:cx + h].copy()
        cv2.rectangle(crop, (x0 - X0, y0 - Y0), (x1 - X0, y1 - Y0), (0, 0, 255), 1)
        crop = cv2.resize(crop, (300, 300))
        for col, th in (((0, 0, 0), 3), ((0, 255, 255), 1)):
            cv2.putText(crop, f"#{i} {k} {cam[:11]} {b['score']:.2f} {rng:.0f}m {z}", (3, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, th)
        tiles.append(crop)
    while len(tiles) % 6:
        tiles.append(np.zeros((300, 300, 3), np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
    cv2.imwrite(a.out, grid)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
