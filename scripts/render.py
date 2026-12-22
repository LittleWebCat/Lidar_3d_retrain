"""Render detections from run_centerpoint.py: BEV (LiDAR) + front/back camera overlays.

    python3 render.py out/dets_s10.jsonl --frames 200,1000          # PNG panels
    python3 render.py out/dets_s10.jsonl --video out/drive.mp4      # whole run as a video
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.environ.get("REC_DIR", os.path.join(os.path.dirname(HERE), "20261125_125612"))
os.environ["REC_DIR"] = REC
sys.path.insert(0, os.path.join(REC, "hdmap_labeling"))
import common as C  # noqa: E402

COLORS = {  # BGR
    "car": (255, 160, 0), "truck": (0, 140, 255), "construction_vehicle": (0, 215, 255),
    "bus": (0, 0, 255), "trailer": (128, 0, 255), "barrier": (160, 160, 160),
    "motorcycle": (255, 0, 255), "bicycle": (200, 120, 255), "pedestrian": (0, 255, 0),
    "traffic_cone": (0, 255, 255),
}
SHORT = {"construction_vehicle": "constr", "traffic_cone": "cone", "pedestrian": "ped", "motorcycle": "moto",
         "bicycle": "bike"}
# BEV window in the calibration frame (x forward, y left), metres
BX, BY, PPM = (-30.0, 50.0), (-40.0, 40.0), 10


def box_corners(b):
    """8 corners (calibration frame): 0-3 bottom, 4-7 top; 0-1 is the front edge."""
    L, W, H = b["size"]
    c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
    x = np.array([L, L, -L, -L]) / 2
    y = np.array([W, -W, -W, W]) / 2
    R = np.array([[c, -s], [s, c]])
    xy = (R @ np.vstack([x, y])).T + b["center"][:2]
    z0, z1 = b["center"][2] - H / 2, b["center"][2] + H / 2
    return np.vstack([np.column_stack([xy, np.full(4, z0)]), np.column_stack([xy, np.full(4, z1)])])


def to_px(xy):
    """calibration-frame xy -> BEV pixel (forward is up)."""
    u = (BY[1] - xy[..., 1]) * PPM
    v = (BX[1] - xy[..., 0]) * PPM
    return np.stack([u, v], -1)


def render_bev(k, dets, thr, ground_z):
    W, H = int((BY[1] - BY[0]) * PPM), int((BX[1] - BX[0]) * PPM)
    img = np.zeros((H, W, 3), np.uint8)
    p = C.scan_xyz(k)
    m = (p[:, 0] > BX[0]) & (p[:, 0] < BX[1]) & (p[:, 1] > BY[0]) & (p[:, 1] < BY[1])
    p = p[m]
    hz = np.clip((p[:, 2] - ground_z) / 2.5, 0, 1)
    uv = to_px(p[:, :2]).astype(int)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    g = (60 + 195 * hz[ok]).astype(np.uint8)
    img[uv[ok, 1], uv[ok, 0]] = np.stack([g, g, g], 1)
    for r in (10, 20, 30, 40, 50):  # range rings
        cv2.circle(img, tuple(to_px(np.array([0.0, 0.0])).astype(int)), r * PPM, (50, 50, 50), 1)
    ego = to_px(np.array([[0.7, 0.95], [0.7, -0.95], [-3.9, -0.95], [-3.9, 0.95]])).astype(np.int32)
    cv2.polylines(img, [ego], True, (255, 255, 255), 2)
    for b in dets:
        if b["score"] < thr:
            continue
        col = COLORS.get(b["label"], (255, 255, 255))
        c = to_px(box_corners(b)[:4, :2]).astype(np.int32)
        cv2.polylines(img, [c], True, col, 2)
        cv2.line(img, tuple(((c[0] + c[1]) // 2)), tuple(c.mean(0).astype(int)), col, 2)  # heading tick
        cv2.putText(img, f"{SHORT.get(b['label'], b['label'])} {b['score']:.2f}", tuple(c.max(0) + [2, 0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    return img


class CamSync:
    """Pick the camera image for a scan and the sensor pose at that image's time."""

    def __init__(self):
        d = np.load(os.path.join(C.OUT, "poses.npz"))
        self.P, ros = d["poses"], d["ros_ns"]
        self.ros0 = int(ros[0])
        self.t = (ros - ros[0]) * 1e-9 + 0.025  # scan mid-time (see hdmap_labeling/camproj.py)
        self.offs = {k: v["offset_s"] for k, v in json.load(open(os.path.join(C.OUT, "time_offsets.json"))).items()}

    def pose_at(self, t):
        j = int(np.clip(np.searchsorted(self.t, t), 1, len(self.t) - 1))
        a = np.clip((t - self.t[j - 1]) / (self.t[j] - self.t[j - 1]), 0, 1)
        T = self.P[j - 1 if a < 0.5 else j].copy()  # rotation: nearest scan (<= 25 ms away)
        T[:3, 3] = (1 - a) * self.P[j - 1][:3, 3] + a * self.P[j][:3, 3]
        return T

    def image_for(self, cam, k):
        idx, wall, files = C.camera_index()[cam]
        off = self.offs.get(cam, -0.1)
        tc = (wall - self.ros0) * 1e-9 + off
        j = int(np.argmin(np.abs(tc - self.t[k])))
        T_scan_to_imgtime = np.linalg.inv(self.pose_at(tc[j])) @ self.P[k]
        return os.path.join(REC, files[j]), T_scan_to_imgtime


EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def render_cam(cam, k, dets, thr, sync, width=800):
    f, T = sync.image_for(cam, k)
    img = cv2.imread(f)
    c = C.calib()[cam]
    Tc = c["T_cam_lidar"] @ T
    for b in sorted(dets, key=lambda b: -np.linalg.norm(b["center"][:2])):  # far first
        if b["score"] < thr:
            continue
        X = box_corners(b)
        Pc = X @ Tc[:3, :3].T + Tc[:3, 3]
        if (Pc[:, 2] < 0.5).any() or ((Pc[:, 2] / np.linalg.norm(Pc, axis=1)) < 0.35).any():
            continue
        uv, _ = cv2.projectPoints(Pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), c["K"], c["D"])
        uv = uv.reshape(-1, 2)
        if not ((uv[:, 0] > -c["W"]) & (uv[:, 0] < 2 * c["W"]) & (uv[:, 1] > -c["H"]) & (uv[:, 1] < 2 * c["H"])).all():
            continue
        col = COLORS.get(b["label"], (255, 255, 255))
        uv = uv.astype(int)
        for i, j in EDGES:
            cv2.line(img, tuple(uv[i]), tuple(uv[j]), col, 3 if (i, j) in ((0, 1), (4, 5), (0, 4), (1, 5)) else 2,
                     cv2.LINE_AA)
        cv2.putText(img, f"{SHORT.get(b['label'], b['label'])} {b['score']:.2f}", tuple(uv[4:].min(0) - [0, 6]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
    h = int(width * img.shape[0] / img.shape[1])
    img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    cv2.putText(img, cam, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def panel(rec, thr, sync, ground_z):
    k = rec["frame"]
    bev = render_bev(k, rec["dets"], thr, ground_z)
    front = render_cam("front_mid", k, rec["dets"], thr, sync)
    back = render_cam("back", k, rec["dets"], thr, sync)
    right = np.vstack([front, back])
    H = max(bev.shape[0], right.shape[0])
    pad = lambda im: cv2.copyMakeBorder(im, 0, H - im.shape[0], 0, 0, cv2.BORDER_CONSTANT)
    out = np.hstack([pad(bev), pad(right)])
    n = sum(b["score"] >= thr for b in rec["dets"])
    cv2.putText(out, f"scan {k}  t={(rec['ros_ns'] - sync.ros0) * 1e-9:6.1f}s  {rec.get('model', 'CenterPoint (nuScenes)')} "
                     f"{rec['sweeps']} sweep(s)  {n} dets >= {thr}  {rec['infer_ms']:.0f} ms",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    y = 44
    for name, col in COLORS.items():
        cv2.putText(out, name, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        y += 16
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dets")
    ap.add_argument("--frames", default=None, help="comma list of scan ids to save as PNG")
    ap.add_argument("--video", default=None)
    ap.add_argument("--step", type=int, default=1, help="use every n-th record for the video")
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.dets)]
    meta_f = os.path.splitext(a.dets)[0] + "_meta.json"
    ground_z = json.load(open(meta_f))["ground_z"] if os.path.exists(meta_f) else -1.75
    sync = CamSync()
    if a.video:
        vw = None
        for i, r in enumerate(recs[::a.step]):
            im = panel(r, a.thr, sync, ground_z)
            if vw is None:
                vw = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (im.shape[1], im.shape[0]))
            vw.write(im)
            if i % 200 == 0:
                print(f"video frame {i}", flush=True)
        vw.release()
        print("wrote", a.video)
    else:
        want = set(int(x) for x in a.frames.split(",")) if a.frames else {r["frame"] for r in recs}
        od = a.outdir or os.path.join(os.path.dirname(os.path.abspath(a.dets)), "panels_" + os.path.splitext(os.path.basename(a.dets))[0])
        os.makedirs(od, exist_ok=True)
        for r in recs:
            if r["frame"] in want:
                f = os.path.join(od, f"{r['frame']:06d}.jpg")
                cv2.imwrite(f, panel(r, a.thr, sync, ground_z), [cv2.IMWRITE_JPEG_QUALITY, 90])
                print("wrote", f)


if __name__ == "__main__":
    main()
