"""Camera-based reference for vehicles at the mapped intersections (independent of the LiDAR models).

Step 1 - 2D detection (needs ultralytics; run in the `yolodet-gpu` env):
    YOLO_CONFIG_DIR=/tmp/yolo_cfg /home/adas/miniconda3/envs/yolodet-gpu/bin/python cam_ref.py detect
Step 2 - lift to 3D with the LiDAR scan, put in map zones, score the detection runs:
    /home/adas/miniconda3/envs/yolodet-gpu/bin/python cam_ref.py eval out/cp_pillar_s10.jsonl ... --names ...

Every vehicle YOLO11x finds (car / bus / truck, conf >= 0.4) in the 7 cameras is located in 3D from
the current LiDAR scan's points inside its image box (nearest solid depth cluster). Duplicates seen
by two cameras are merged. Each camera vehicle is then put into the intersection zones of
intersection_eval.py (far / left / right / entry leg, in / out lane, inside) and a LiDAR model
"finds" it when >= 30% of its LiDAR points fall inside one of the model's vehicle boxes
(score >= --thr, box grown by 0.5 m) - i.e. both see the same object.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from intersection_eval import RANGES, RNAMES, VEH, Intersection, load_poses  # noqa: E402
from render import C, CamSync, box_corners  # noqa: E402

CAMS = ["front_mid", "front_narrow", "front_left", "front_right", "back_left", "back_right", "back"]
YOLO_VEH = {2: "car", 5: "bus", 7: "truck"}
OUT = os.path.join(HERE, "out", "cam_ref")


def intersections(radius=60.0):
    P = load_poses()
    m = json.load(open(os.path.join(C.REC, "hdmap_labeling", "output", "hdmap_refined.json")))
    lanes = {l["id"]: l for l in m["lanes"]}
    return P, [Intersection(it, lanes, P, radius) for it in m["intersections"] if len(it["legs"]) >= 3]


def frames_to_check(inters, step):
    fr = sorted(set().union(*[I.frames for I in inters]))
    return [k for k in fr if k % step == 0]


def detect(a):
    from ultralytics import YOLO
    P, inters = intersections()
    frames = frames_to_check(inters, a.step)
    sync = CamSync()
    model = YOLO(a.weights)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "yolo2d.jsonl"), "w") as f:
        for i, k in enumerate(frames):
            for cam in CAMS:
                path, _ = sync.image_for(cam, k)
                r = model.predict(path, imgsz=a.imgsz, conf=0.25, classes=list(YOLO_VEH), verbose=False)[0]
                boxes = [dict(cls=YOLO_VEH[int(c)], conf=round(float(s), 3), xyxy=np.round(b, 1).tolist())
                         for b, s, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                            r.boxes.cls.cpu().numpy())]
                f.write(json.dumps(dict(frame=k, cam=cam, image=os.path.relpath(path, C.REC), boxes=boxes)) + "\n")
            if i % 50 == 0:
                print(f"[{i + 1}/{len(frames)}] frame {k}", flush=True)
    print("wrote", os.path.join(OUT, "yolo2d.jsonl"))


def lift(rec, sync, ground_z, min_conf, cal, cache):
    """2D boxes of one image -> list of 3D clusters (points in the scan's calibration frame)."""
    k, cam = rec["frame"], rec["cam"]
    if k not in cache:
        cache.clear()
        cache[k] = C.scan_xyz(k)
    pts = cache[k]
    pts = pts[pts[:, 2] > ground_z + 0.35]  # off the road surface
    pts = pts[np.linalg.norm(pts[:, :2], axis=1) > 3.0]  # not the ego car (roof, sensor mount)
    c = cal[cam]
    _, T = sync.image_for(cam, k)
    Tc = c["T_cam_lidar"] @ T
    pc = pts @ Tc[:3, :3].T + Tc[:3, 3]
    front = pc[:, 2] > 1.0
    pts, pc = pts[front], pc[front]
    uv, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), c["K"], c["D"])
    uv = uv.reshape(-1, 2)
    out = []
    for b in rec["boxes"]:
        if b["conf"] < min_conf:
            continue
        x0, y0, x1, y1 = b["xyxy"]
        w, h = x1 - x0, y1 - y0
        if h < 12:
            continue
        # shrink the box a little so road / background around the car is not picked up
        m = (uv[:, 0] > x0 + 0.15 * w) & (uv[:, 0] < x1 - 0.15 * w) & (uv[:, 1] > y0 + 0.1 * h) & (uv[:, 1] < y1 - 0.15 * h)
        if m.sum() < 4:
            out.append(dict(cam=cam, cls=b["cls"], conf=b["conf"], box_h=round(h, 1), n_pts=int(m.sum()), pts=None))
            continue
        d = np.linalg.norm(pc[m], axis=1)
        xc = pc[m][:, 0]  # camera-frame lateral coordinate
        hist, edges = np.histogram(d, bins=np.arange(0, d.max() + 1.0, 0.5))
        dens = np.convolve(hist, np.ones(3), "same")
        sel = None
        # nearest depth cluster that is as wide as a vehicle at that depth; skips poles, cones, signs
        # and fences in front of the car (which would put the vehicle at the wrong place)
        for i0 in np.where(dens >= 4)[0]:
            cand = (d >= edges[i0] - 0.5) & (d <= edges[i0] + 4.0)
            if cand.sum() < 4:
                continue
            want = 0.7 * w * np.median(d[cand]) / c["K"][0, 0]  # metric width of the shrunk box
            if np.ptp(xc[cand]) >= 0.4 * want:
                sel = cand
                break
        if sel is None:
            out.append(dict(cam=cam, cls=b["cls"], conf=b["conf"], box_h=round(h, 1), n_pts=0, pts=None))
            continue
        out.append(dict(cam=cam, cls=b["cls"], conf=b["conf"], box_h=round(h, 1), n_pts=int(sel.sum()),
                        pts=pts[m][sel], xyxy=b["xyxy"], image=rec["image"]))
    return out


def in_box(p, b, grow=0.5):
    """Points p (N,3) inside box b (calibration frame dict) grown by `grow` metres."""
    c = np.array(b["center"])
    cy, sy = np.cos(b["yaw"]), np.sin(b["yaw"])
    d = p[:, :2] - c[:2]
    lx, ly = d @ [cy, sy], d @ [-sy, cy]
    L, W, H = b["size"]
    return (np.abs(lx) < L / 2 + grow) & (np.abs(ly) < W / 2 + grow) & (np.abs(p[:, 2] - c[2]) < H / 2 + grow)


def build_reference(a):
    P, inters = intersections()
    meta = json.load(open(os.path.join(HERE, "out", "dets_s10_meta.json")))
    sync, cal, cache = CamSync(), C.calib(), {}
    recs = [json.loads(l) for l in open(os.path.join(OUT, "yolo2d.jsonl"))]
    by_frame = defaultdict(list)
    for r in recs:
        by_frame[r["frame"]].append(r)
    ref = {}
    for i, (k, rs) in enumerate(sorted(by_frame.items())):
        objs = [o for r in rs for o in lift(r, sync, meta["ground_z"], a.min_conf, cal, cache)]
        I = min([I for I in inters if k in I.frames], key=lambda I: np.linalg.norm(P[k][:2, 3] - I.c))
        merged = []
        for o in sorted([o for o in objs if o["pts"] is not None], key=lambda o: -o["n_pts"]):
            cen = np.median(o["pts"], 0)
            dup = [q for q in merged if np.linalg.norm(q["cen"][:2] - cen[:2]) < 2.0]
            if dup:
                dup[0]["cams"].append(o["cam"])
                dup[0]["conf"] = max(dup[0]["conf"], o["conf"])
                continue
            ray = cen[:2] / max(np.linalg.norm(cen[:2]), 1e-6)
            cw = P[k][:2, :2] @ (cen[:2] + 1.0 * ray) + P[k][:2, 3]  # ~1 m behind the visible surface
            merged.append(dict(cen=cen, pts=o["pts"], cams=[o["cam"]], cls=o["cls"], conf=o["conf"],
                               xyxy=o["xyxy"], image=o["image"],
                               box_h=o["box_h"], zone=I.zone(cw), kind=I.kind, inter=I.id,
                               range=float(np.linalg.norm(cen[:2]))))
        ref[k] = dict(objs=merged, no_lidar=[o for o in objs if o["pts"] is None])
        if i % 100 == 0:
            print(f"lifted {i + 1}/{len(by_frame)} frames", flush=True)
    return P, ref


def project_box(b, cam, k, sync, cal):
    """Image rectangle of a 3D box (calibration frame) in camera `cam`, or None if not fully in view."""
    c = cal[cam]
    _, T = sync.image_for(cam, k)
    Tc = c["T_cam_lidar"] @ T
    X = box_corners(b) @ Tc[:3, :3].T + Tc[:3, 3]
    if (X[:, 2] < 1.0).any() or ((X[:, 2] / np.linalg.norm(X, axis=1)) < 0.5).any():
        return None
    uv, _ = cv2.projectPoints(X.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), c["K"], c["D"])
    uv = uv.reshape(-1, 2)
    x0, y0 = uv.min(0)
    x1, y1 = uv.max(0)
    if x0 < 0 or y0 < 0 or x1 > c["W"] or y1 > c["H"]:
        return None
    return x0, y0, x1, y1


def camera_confirm(runs, names, yolo, P, inters, thr):
    """Share of each model's vehicle boxes (in intersection zones, fully inside some camera image)
    that overlap a YOLO vehicle box (any confidence >= 0.25), by range."""
    sync, cal = CamSync(), C.calib()
    res = {n: defaultdict(lambda: [0, 0]) for n in names}
    for (k, cam), boxes2d in yolo.items():
        its = [I for I in inters if k in I.frames]
        if not its:
            continue
        I = min(its, key=lambda I: np.linalg.norm(P[k][:2, 3] - I.c))
        yb = np.array([b["xyxy"] for b in boxes2d]).reshape(-1, 4)
        for n, run in zip(names, runs):
            if k not in run:
                continue
            for b in run[k]["dets"]:
                if b["label"] not in VEH or b["score"] < thr:
                    continue
                w = P[k][:2, :2] @ np.array(b["center"][:2]) + P[k][:2, 3]
                if I.zone(w) is None:
                    continue
                r = project_box(b, cam, k, sync, cal)
                if r is None:
                    continue
                ix = np.clip(np.minimum(yb[:, 2], r[2]) - np.maximum(yb[:, 0], r[0]), 0, None)
                iy = np.clip(np.minimum(yb[:, 3], r[3]) - np.maximum(yb[:, 1], r[1]), 0, None)
                inter = ix * iy
                area = (r[2] - r[0]) * (r[3] - r[1]) + (yb[:, 2] - yb[:, 0]) * (yb[:, 3] - yb[:, 1]) - inter
                ok = bool(len(yb) and (inter / np.maximum(area, 1e-6)).max() >= 0.2)
                rng = float(np.linalg.norm(b["center"][:2]))
                rb = RNAMES[[i for i, (lo, hi) in enumerate(RANGES) if lo <= rng < hi][0]]
                res[n][rb][0] += ok
                res[n][rb][1] += 1
    return res


def evaluate(a):
    P, ref = build_reference(a)
    names = a.names or [os.path.basename(p) for p in a.runs]
    runs = [{r["frame"]: r for r in map(json.loads, open(p))} for p in a.runs]
    found = {n: defaultdict(lambda: [0, 0]) for n in names}
    per_obj = []
    for k, R in sorted(ref.items()):
        if any(k not in run for run in runs):
            continue
        for o in R["objs"]:
            if o["zone"] is None:
                continue
            rb = RNAMES[[i for i, (lo, hi) in enumerate(RANGES) if lo <= o["range"] < hi][0]]
            hit = {}
            for n, run in zip(names, runs):
                boxes = [b for b in run[k]["dets"] if b["label"] in VEH and b["score"] >= a.thr]
                ok = any(in_box(o["pts"], b).mean() >= 0.3 for b in boxes)
                best = max([b["score"] for b in run[k]["dets"] if b["label"] in VEH and in_box(o["pts"], b).mean() >= 0.3],
                           default=0.0)
                hit[n] = round(best, 3)
                z = o["zone"]
                for key in ((o["kind"], z, "all"), (o["kind"], z, rb), ("any", z.split("/")[-1] if z != "inside" else z, rb)):
                    found[n][key][0] += ok
                    found[n][key][1] += 1
            per_obj.append(dict(frame=k, inter=o["inter"], kind=o["kind"], zone=o["zone"], range=round(o["range"], 1),
                                cams=o["cams"], cls=o["cls"], conf=o["conf"], n_pts=len(o["pts"]),
                                xyxy=o["xyxy"], image=o["image"],
                                center=np.round(o["cen"], 2).tolist(), best_score=hit))
    no_lidar = sum(len(R["no_lidar"]) for R in ref.values())
    yolo = {}
    for r in map(json.loads, open(os.path.join(OUT, "yolo2d.jsonl"))):
        yolo[(r["frame"], r["cam"])] = r["boxes"]
    _, inters = intersections()
    conf = camera_confirm(runs, names, yolo, P, inters, a.thr)
    out = os.path.join(OUT, "cam_eval.json")
    json.dump(dict(thr=a.thr, runs=dict(zip(names, a.runs)), no_lidar_support=no_lidar,
                   found={n: {"|".join(k): v for k, v in f.items()} for n, f in found.items()},
                   camera_confirmed={n: dict(c) for n, c in conf.items()}, objects=per_obj),
              open(out, "w"))
    print(f"camera vehicles with LiDAR support in an intersection zone: {len(per_obj)} vehicle-frames "
          f"({no_lidar} camera boxes had < 4 LiDAR points and are left out)\n"
          f"cells = share found by the model (box >= {a.thr})\n")
    zones = ["far/in", "far/out", "left/in", "left/out", "right/in", "right/out", "entry/in", "entry/out", "inside",
             "far/curb", "left/curb", "right/curb", "entry/curb"]
    for kind in ("4-way", "T"):
        print(f"--- {kind} ---")
        print(f"{'zone':12s}{'n':>7s}" + "".join(f"{n:>13s}" for n in names))
        for z in zones:
            n = found[names[0]].get((kind, z, "all"), [0, 0])[1]
            if n:
                print(f"{z:12s}{n:7d}" + "".join(f"{found[nm][(kind, z, 'all')][0] / n:>13.1%}" for nm in names))
    print("\n--- all intersections, by lane direction and range ---")
    for z in ("in", "out", "inside", "curb"):
        for rb in RNAMES:
            n = found[names[0]].get(("any", z, rb), [0, 0])[1]
            if n:
                print(f"{z + ' ' + rb:18s}{n:7d}" + "".join(f"{found[nm][('any', z, rb)][0] / n:>13.1%}" for nm in names))
    print("\n--- model vehicle boxes seen by a camera: share with a YOLO vehicle on them (n = box-views) ---")
    for rb in RNAMES:
        print(f"{rb:18s}" + "".join(f"{conf[nm][rb][0] / max(conf[nm][rb][1], 1):>8.1%} n={conf[nm][rb][1]:<5d}" for nm in names))
    print("\nwrote", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect")
    d.add_argument("--weights", default="/home/adas/Downloads/yolo11x.pt")
    d.add_argument("--imgsz", type=int, default=1280)
    d.add_argument("--step", type=int, default=4, help="every n-th scan inside the intersection windows")
    e = sub.add_parser("eval")
    e.add_argument("runs", nargs="+")
    e.add_argument("--names", nargs="+", default=None)
    e.add_argument("--thr", type=float, default=0.3)
    e.add_argument("--min-conf", type=float, default=0.4)
    a = ap.parse_args()
    detect(a) if a.cmd == "detect" else evaluate(a)


if __name__ == "__main__":
    main()
