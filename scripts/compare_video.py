"""Side-by-side comparison video of two detection runs, made for the fine-tuning result.

    python3 compare_video.py out/ft/cv/P-tuned.jsonl out/ft/cv/P-ft-blend_heldout.jsonl \
        --names "P-tuned" "Fine-tuned (blend)" --thr 0.4 0.5 --out out/ft/cv/P-tuned_vs_finetuned.mp4
    ... --frames 2204,2656          # test JPGs instead of the video

Each column: the front camera on top, a top-down LiDAR view of the whole +-77 m detection square
below. Each model is drawn at its own score threshold. A white ring marks a box the other model
does not have at its threshold (same class group, centre within 2.5 m for vehicles, 1 m otherwise).
The run is split into segments where scan ids jump (the held-out intersections). Each segment
gets a title card; there is an intro card and an outro card with the held-out numbers. Segments
render in parallel and are joined with ffmpeg (H.264).
"""
import argparse
import json
import os
import subprocess
import tempfile
from multiprocessing import Pool

import cv2
import numpy as np

from cam_ref import intersections
from render import COLORS, EDGES, SHORT, C, CamSync, box_corners

GROUP = {"car": "veh", "truck": "veh", "construction_vehicle": "veh", "bus": "veh", "trailer": "veh",
         "pedestrian": "ped", "motorcycle": "cyc", "bicycle": "cyc", "barrier": "barrier", "traffic_cone": "cone"}
GATE = {"veh": 2.5, "ped": 1.0, "cyc": 1.0, "barrier": 1.0, "cone": 1.0}
COL_W, HEAD_H, BANNER_H, FOOT_H, SEP = 800, 62, 36, 34, 4
CROP_Y = (170, 790)                # camera rows kept (drops sky and bonnet)
CAM_H = round(COL_W * (CROP_Y[1] - CROP_Y[0]) / 1920 / 2) * 2
R_BEV = 77.0                       # top-down view covers +-R_BEV m around the sensor
PPM = COL_W / (2 * R_BEV)
GROUND_Z = -1.75
FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA

# filled in per worker
G = {}


def text(img, s, org, scale, col, th=1, outline=True):
    if outline:
        cv2.putText(img, s, org, FONT, scale, (0, 0, 0), th + 3, AA)
    cv2.putText(img, s, org, FONT, scale, col, th, AA)


def unique_flags(dets, other):
    """True for each box with no same-group box in `other` within the gate."""
    oc = np.array([o["center"][:2] for o in other]).reshape(-1, 2)
    og = np.array([GROUP[o["label"]] for o in other])
    flags = []
    for b in dets:
        g = GROUP[b["label"]]
        m = og == g
        flags.append(not (m.any() and np.linalg.norm(oc[m] - b["center"][:2], axis=1).min() < GATE[g]))
    return flags


def to_px(xy):
    """calibration-frame xy (x forward, y left) -> BEV pixel, forward up, sensor in the centre."""
    return np.stack([(R_BEV - xy[..., 1]) * PPM, (R_BEV - xy[..., 0]) * PPM], -1)


def draw_bev(base, dets, uniq):
    img = base.copy()
    for b, u in zip(dets, uniq):
        col = COLORS.get(b["label"], (255, 255, 255))
        c = to_px(box_corners(b)[:4, :2]).astype(np.int32)
        cv2.polylines(img, [c], True, col, 2, AA)
        cv2.line(img, tuple((c[0] + c[1]) // 2), tuple(c.mean(0).astype(int)), col, 1, AA)
        if u:
            r = int((max(b["size"][:2]) / 2 + 2.0) * PPM)
            cv2.circle(img, tuple(c.mean(0).astype(int)), r, (255, 255, 255), 2, AA)
            text(img, f"{SHORT.get(b['label'], b['label'])} {b['score']:.2f}", tuple(c.max(0) + [3, 0]), 0.4, col)
    return img


def bev_base(k):
    """Scan points shaded by height, range rings, the mapped intersection outline and the ego car."""
    n = COL_W
    img = np.zeros((n, n, 3), np.uint8)
    p = C.scan_xyz(k)
    p = p[(np.abs(p[:, 0]) < R_BEV) & (np.abs(p[:, 1]) < R_BEV)]
    uv = to_px(p[:, :2]).astype(int)
    ok = (uv >= 0).all(1) & (uv < n).all(1)
    g = (70 + 185 * np.clip((p[ok, 2] - GROUND_Z) / 2.5, 0, 1)).astype(np.uint8)
    img[uv[ok, 1], uv[ok, 0]] = g[:, None]
    o = tuple(to_px(np.zeros(2)).astype(int))
    for r in (25, 50, 75):
        cv2.circle(img, o, int(r * PPM), (90, 90, 90) if r == 50 else (55, 55, 55), 1, AA)
        text(img, f"{r} m", (o[0] + 4, o[1] - int(r * PPM) + 14), 0.4, (150, 150, 150), outline=False)
    Tinv = np.linalg.inv(G["P"][k])
    for I in G["inters"]:
        w = I.path.vertices
        s = w @ Tinv[:2, :2].T + Tinv[:2, 3]
        cv2.polylines(img, [to_px(s).astype(np.int32)], True, (110, 90, 0), 1, AA)
    ego = to_px(np.array([[0.7, 0.95], [0.7, -0.95], [-3.9, -0.95], [-3.9, 0.95]])).astype(np.int32)
    cv2.fillPoly(img, [ego], (255, 255, 255))
    return img


def project(b, Tc, c):
    X = box_corners(b)
    Pc = X @ Tc[:3, :3].T + Tc[:3, 3]
    if (Pc[:, 2] < 0.5).any() or ((Pc[:, 2] / np.linalg.norm(Pc, axis=1)) < 0.35).any():
        return None
    uv, _ = cv2.projectPoints(Pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), c["K"], c["D"])
    uv = uv.reshape(-1, 2)
    if not ((uv[:, 0] > -c["W"]) & (uv[:, 0] < 2 * c["W"]) & (uv[:, 1] > -c["H"]) & (uv[:, 1] < 2 * c["H"])).all():
        return None
    return uv.astype(int)


def draw_cam(raw, Tc, c, dets, uniq):
    img = raw.copy()
    order = sorted(range(len(dets)), key=lambda i: -np.linalg.norm(dets[i]["center"][:2]))  # far first
    for i in order:
        b, u = dets[i], uniq[i]
        uv = project(b, Tc, c)
        if uv is None:
            continue
        col = COLORS.get(b["label"], (255, 255, 255))
        if u:
            for e0, e1 in EDGES:
                cv2.line(img, tuple(uv[e0]), tuple(uv[e1]), (255, 255, 255), 9, AA)
        for e0, e1 in EDGES:
            cv2.line(img, tuple(uv[e0]), tuple(uv[e1]), col, 4, AA)
        if u:  # labels only on the differences; far boxes overlap on the horizon otherwise
            text(img, f"{SHORT.get(b['label'], b['label'])} {b['score']:.2f}", tuple(uv[4:].min(0) - [0, 8]), 1.1, col, 2)
    return cv2.resize(img[CROP_Y[0]:CROP_Y[1]], (COL_W, CAM_H), interpolation=cv2.INTER_AREA)


def compose(recA, recB, seg_title):
    k = recA["frame"]
    assert recB["frame"] == k
    names, thrs = G["names"], G["thr"]
    dets = [[b for b in r["dets"] if b["score"] >= t] for r, t in zip((recA, recB), thrs)]
    uniq = [unique_flags(dets[0], dets[1]), unique_flags(dets[1], dets[0])]
    path, T = G["sync"].image_for(G["cam"], k)
    raw = cv2.imread(path)
    c = G["calib"][G["cam"]]
    Tc = c["T_cam_lidar"] @ T
    base = bev_base(k)
    cols = []
    for i in range(2):
        head = np.full((HEAD_H, COL_W, 3), 30, np.uint8)
        veh = [b for b in dets[i] if GROUP[b["label"]] == "veh"]
        far = sum(np.hypot(*b["center"][:2]) >= 50 for b in veh)
        ped = sum(GROUP[b["label"]] == "ped" for b in dets[i])
        text(head, f"{names[i]}  (score >= {thrs[i]})", (10, 25), 0.75, (255, 255, 255), 2, outline=False)
        text(head, f"vehicles {len(veh):2d}   beyond 50 m {far:2d}   pedestrians {ped:2d}   only this model {sum(uniq[i]):2d}",
             (10, 52), 0.6, (200, 200, 200), 1, outline=False)
        cols.append(np.vstack([head, draw_cam(raw, Tc, c, dets[i], uniq[i]), draw_bev(base, dets[i], uniq[i])]))
    sep = np.full((cols[0].shape[0], SEP, 3), 255, np.uint8)
    body = np.hstack([cols[0], sep, cols[1]])
    W = body.shape[1]
    banner = np.full((BANNER_H, W, 3), 0, np.uint8)
    t = (recA["ros_ns"] - G["sync"].ros0) * 1e-9
    text(banner, f"{seg_title}      scan {k}   t = {t:5.1f} s", (10, 25), 0.7, (255, 255, 255), 2, outline=False)
    foot = np.full((FOOT_H, W, 3), 0, np.uint8)
    x = 10
    for name, col in COLORS.items():
        s = SHORT.get(name, name)
        text(foot, s, (x, 23), 0.55, col, 1, outline=False)
        x += cv2.getTextSize(s, FONT, 0.55, 1)[0][0] + 18
    cv2.circle(foot, (x + 14, 17), 11, (255, 255, 255), 2, AA)
    text(foot, "= box the other model does not have", (x + 32, 23), 0.55, (255, 255, 255), 1, outline=False)
    text(foot, "LiDAR view +-77 m, forward up", (W - 300, 23), 0.55, (170, 170, 170), 1, outline=False)
    return np.vstack([banner, body, foot])


def frame_size():
    return 2 * COL_W + SEP, BANNER_H + HEAD_H + CAM_H + COL_W + FOOT_H


def card(lines):
    W, H = frame_size()
    img = np.full((H, W, 3), 18, np.uint8)
    y = H // 2 - 26 * len(lines)
    for s, scale, col in lines:
        th = 2 if scale >= 0.9 else 1
        w = cv2.getTextSize(s, FONT, scale, th)[0][0]
        text(img, s, ((W - w) // 2, y), scale, col, th, outline=False)
        y += int(58 * max(scale, 0.8))
    return img


def init_worker(names, thr, cam):
    G.update(names=names, thr=thr, cam=cam, sync=CamSync(), calib=C.calib())
    G["P"], G["inters"] = intersections()


def encode(frames_iter, out, fps):
    W, H = frame_size()
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "23",
                          "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    n = 0
    for im in frames_iter:
        assert im.shape[:2] == (H, W), im.shape
        p.stdin.write(im.tobytes())
        n += 1
    p.stdin.close()
    assert p.wait() == 0, out
    return n


def render_part(job):
    kind, out, fps, payload = job
    if kind == "card":
        lines, secs = payload
        im = card(lines)
        n = encode((im for _ in range(int(secs * fps))), out, fps)
    else:
        title, pairs = payload
        n = encode((compose(a, b, title) for a, b in pairs), out, fps)
    print(f"wrote {os.path.basename(out)} ({n} frames)", flush=True)
    return out


def segments(pairs, gap=10):
    segs, cur = [], [pairs[0]]
    for p in pairs[1:]:
        if p[0]["frame"] - cur[-1][0]["frame"] > gap:
            segs.append(cur)
            cur = []
        cur.append(p)
    segs.append(cur)
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--thr", nargs=2, type=float, default=[0.5, 0.5])
    ap.add_argument("--cam", default="front_mid")
    ap.add_argument("--fps", type=float, default=10, help="10 = real time for every-second-scan runs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default=None, help="comma list: write test JPGs next to --out instead")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--intro", nargs="*", default=[], help="extra intro-card lines")
    ap.add_argument("--outro", nargs="*", default=[], help="outro-card lines (first one is the heading)")
    a = ap.parse_args()
    A = {r["frame"]: r for r in map(json.loads, open(a.run_a))}
    B = {r["frame"]: r for r in map(json.loads, open(a.run_b))}
    pairs = [(A[k], B[k]) for k in sorted(set(A) & set(B))]
    init_worker(a.names, a.thr, a.cam)
    P, inters = G["P"], G["inters"]
    segs = segments(pairs)
    titles = []
    for i, s in enumerate(segs):
        fr = {p[0]["frame"] for p in s}
        I = max(inters, key=lambda I: len(fr & set(I.frames)))
        model = s[0][1].get("model", "")
        fold = model.split("[")[1].split("]")[0] if "fine-tuned [" in model else ""
        titles.append((f"Intersection {i + 1} of {len(segs)} ({I.kind})", I.kind, s[0][0]["frame"], s[-1][0]["frame"], fold))

    if a.frames:
        want = {int(x) for x in a.frames.split(",")}
        for (t, *_), s in zip(titles, segs):
            for p in s:
                if p[0]["frame"] in want:
                    o = os.path.splitext(a.out)[0] + f"_{p[0]['frame']:06d}.jpg"
                    cv2.imwrite(o, compose(*p, t), [cv2.IMWRITE_JPEG_QUALITY, 90])
                    print("wrote", o)
        return

    tmp = tempfile.mkdtemp(prefix="cmpvid_", dir=os.path.dirname(os.path.abspath(a.out)))
    W = (255, 255, 255)
    grey = (180, 180, 180)
    jobs = [("card", os.path.join(tmp, "00_intro.mp4"), a.fps, (
        [(f"{a.names[0]}  vs  {a.names[1]}", 1.3, W), ("", 0.6, W)]
        + [(s, 0.75, grey) for s in a.intro]
        + [("", 0.6, W), ("White ring = a box the other model does not have.", 0.75, W)], 7))]
    for i, ((t, kind, f0, f1, fold), s) in enumerate(zip(titles, segs)):
        sub = f"scans {f0}-{f1}" + (f", fine-tuned model: {fold} (never trained on this intersection)" if fold else "")
        jobs.append(("card", os.path.join(tmp, f"{i + 1:02d}a_card.mp4"), a.fps, ([(t, 1.3, W), (sub, 0.75, grey)], 2)))
        # split long segments so the workers stay busy
        for j in range(0, len(s), 200):
            jobs.append(("seg", os.path.join(tmp, f"{i + 1:02d}b_{j:04d}.mp4"), a.fps, (t, s[j:j + 200])))
    if a.outro:
        jobs.append(("card", os.path.join(tmp, "99_outro.mp4"), a.fps,
                     ([(a.outro[0], 1.0, W), ("", 0.6, W)] + [(s, 0.75, grey) for s in a.outro[1:]], 8)))
    with Pool(a.workers, initializer=init_worker, initargs=(a.names, a.thr, a.cam)) as pool:
        parts = pool.map(render_part, jobs, chunksize=1)
    lst = os.path.join(tmp, "list.txt")
    with open(lst, "w") as f:
        for p in sorted(parts):
            f.write(f"file '{p}'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                    "-movflags", "+faststart", a.out], check=True)
    for p in parts + [lst]:
        os.remove(p)
    os.rmdir(tmp)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
