"""Run the pretrained nuScenes CenterPoint (mmdet3d 0.17.1) on the Ouster OS1-128 recording.

Run with the `open-mmlab` conda env:
    /home/adas/miniconda3/envs/open-mmlab/bin/python run_centerpoint.py --sweeps 10 --out out/dets_s10.jsonl
    ... --model pillar --out out/pillar_s10.jsonl   # PointPillars variant

Output: one JSON line per LiDAR scan. Boxes are in the recording's calibration frame
(x forward, y left, z up, metres - the same frame as hdmap_labeling/output/poses.npz):
    center [x,y,z] (box centre), size [length,width,height], yaw (rad, about z, 0 = +x),
    vel [vx,vy] (m/s, absolute, only meaningful with --sweeps > 1), score, label.
"""
import argparse
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.environ.get("REC_DIR", os.path.join(os.path.dirname(HERE), "20261125_125612"))
os.environ["REC_DIR"] = REC
sys.path.insert(0, os.path.join(REC, "hdmap_labeling"))
import common as C  # noqa: E402

MMDET3D = "/home/adas/mmdetection3d"
# --model choices: (display name, config, checkpoint)
MODELS = {
    "voxel": ("CenterPoint (nuScenes)",
              f"{MMDET3D}/configs/centerpoint/centerpoint_0075voxel_second_secfpn_dcn_circlenms_4x8_cyclic_20e_nus.py",
              f"{MMDET3D}/checkpoints/centerpoint_0075voxel_second_secfpn_dcn_circlenms_4x8_cyclic_20e_nus_20200930_201619-67c8496f.pth"),
    "pillar": ("CenterPoint-PointPillars (nuScenes)",
               f"{MMDET3D}/configs/centerpoint/centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus.py",
               f"{MMDET3D}/checkpoints/centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus_20201004_170716-a134a233.pth"),
}
CFG, CKPT = MODELS["voxel"][1:]
CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier",
           "motorcycle", "bicycle", "pedestrian", "traffic_cone"]

# Roof / sensor-mount returns in the calibration frame (measured from the data: x -1.56..0.44,
# |y| < 0.68, z -0.41..-0.12 m).
EGO_BOX = np.array([[-1.8, 0.7], [-0.9, 0.9], [-0.7, 0.2]])
NUS_LIDAR_HEIGHT = 1.84  # nuScenes LIDAR_TOP height above the road


def stub_missing_eval_deps(roots=("numba", "lyft_dataset_sdk", "pandas", "trimesh", "plyfile", "skimage",
                                  "networkx")):
    """The open-mmlab env lacks some mmdet3d deps that are only used for dataset evaluation /
    train-time augmentation (numba, lyft_dataset_sdk, trimesh, ...). Inference never calls them,
    so register no-op stand-ins instead of changing the env. Also restore numpy aliases removed in
    numpy 1.24 that mmdet3d 0.17 still references. Only modules that are really missing get stubbed."""
    import importlib.abc
    import importlib.machinery
    import types

    for name, val in dict(int=int, float=float, bool=bool, long=int, object=object, str=str).items():
        if not hasattr(np, name):
            setattr(np, name, val)

    class _Any:
        def __call__(self, *a, **k):
            return a[0] if len(a) == 1 and callable(a[0]) and not k else self

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return self

        def __mro_entries__(self, bases):
            return (object,)

    class _Stub(types.ModuleType):
        __path__ = []

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            if name.endswith("Warning"):
                return type(name, (Warning,), {})
            if name.endswith(("Error", "Exception")):
                return type(name, (Exception,), {})
            return _Any()

    roots = set(roots)

    class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname.split(".")[0] in roots:
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            return None

        def create_module(self, spec):
            return _Stub(spec.name)

        def exec_module(self, module):
            pass

    import importlib.util
    for r in list(roots):
        if importlib.util.find_spec(r) is not None:
            roots.discard(r)
    sys.meta_path.append(_Finder())


class FastHardVoxelization(torch.nn.Module):
    """Drop-in for mmcv's hard `Voxelization` (eval mode) with identical output, ~50x faster.

    mmcv 1.x assigns voxel ids with a single-thread CUDA loop over all points, which costs ~360 ms
    for a 10-sweep Ouster frame (~760k points) and hides the real network speed. Same rules here:
    voxels numbered in order of their first point, first `max_num_points` points of each voxel
    kept in input order, at most `max_voxels`, coors returned as (z, y, x)."""

    def __init__(self, layer):
        super().__init__()
        self.max_points = int(layer.max_num_points)
        self.max_voxels = int(layer.max_voxels[1])
        self.vsize = torch.tensor(layer.voxel_size, dtype=torch.float32)
        r = torch.tensor(layer.point_cloud_range, dtype=torch.float32)
        self.vmin = r[:3]
        self.grid = torch.round((r[3:] - r[:3]) / self.vsize).long()

    def forward(self, pts):
        dev = pts.device
        c = torch.floor((pts[:, :3] - self.vmin.to(dev)) / self.vsize.to(dev)).long()
        g = self.grid.to(dev)
        ok = ((c >= 0) & (c < g)).all(1)
        pi = torch.nonzero(ok).squeeze(1)
        c = c[pi]
        n = len(pi)
        key = (c[:, 2] * g[1] + c[:, 1]) * g[0] + c[:, 0]
        ar = torch.arange(n, device=dev)
        perm = torch.argsort(key * n + ar)                 # by voxel, then input order (torch 1.9 safe)
        sk = key[perm]
        new_grp = torch.ones(n, dtype=torch.bool, device=dev)
        new_grp[1:] = sk[1:] != sk[:-1]
        starts = torch.nonzero(new_grp).squeeze(1)
        grp = torch.cumsum(new_grp.long(), 0) - 1
        first = perm[starts]                               # first point of each voxel
        order = torch.argsort(first)                       # voxels by first appearance
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order), device=dev)
        vid = rank[grp]
        pos = ar - starts[grp]
        keep = (pos < self.max_points) & (vid < self.max_voxels)
        nv = min(len(order), self.max_voxels)
        voxels = pts.new_zeros((nv, self.max_points, pts.shape[1]))
        voxels[vid[keep], pos[keep]] = pts[pi[perm[keep]]]
        cnt = torch.bincount(grp, minlength=len(starts))[order[:nv]]
        vc = c[first[order[:nv]]]
        coors = torch.stack([vc[:, 2], vc[:, 1], vc[:, 0]], 1).int()
        return voxels, coors, cnt.clamp(max=self.max_points).int()


def fast_circle_nms(dets, thresh, post_max_size=83):
    """Same result as mmdet3d's `circle_nms`, whose numba JIT is unavailable in this env (pure Python,
    O(n^2) loop). Greedy over boxes by score; each kept box suppresses later ones within sqrt(thresh)."""
    order = dets[:, 2].argsort()[::-1].astype(np.int32)  # same sort call as mmdet3d -> same tie order
    xs, ys = dets[order, 0], dets[order, 1]
    sup = np.zeros(len(order), bool)
    keep = []
    for i in range(len(order)):
        if sup[i]:
            continue
        keep.append(order[i])
        if len(keep) >= post_max_size:
            break
        sup[i + 1:] |= (xs[i] - xs[i + 1:]) ** 2 + (ys[i] - ys[i + 1:]) ** 2 <= thresh
    return keep[:post_max_size]


def estimate_ground_z(frames):
    """Mode of low z values 4-20 m from the sensor -> road height in the calibration frame."""
    zs = []
    for k in frames:
        p = C.scan_xyz(k)
        r = np.linalg.norm(p[:, :2], axis=1)
        z = p[(r > 4) & (r < 20) & (p[:, 2] < -1.2), 2]
        h, e = np.histogram(z, bins=np.arange(-3.0, -1.2, 0.02))
        zs.append(e[np.argmax(h)] + 0.01)
    return float(np.median(zs))


class ScanCache:
    """Scans in the calibration frame, ego points removed; keeps the last few in memory."""

    def __init__(self, size=16):
        self.size, self.d = size, OrderedDict()

    def get(self, k):
        if k not in self.d:
            p, refl, _ = C.scan_xyz(k, with_attr=True)
            b = EGO_BOX
            ego = ((p[:, 0] > b[0, 0]) & (p[:, 0] < b[0, 1]) & (p[:, 1] > b[1, 0]) & (p[:, 1] < b[1, 1])
                   & (p[:, 2] > b[2, 0]) & (p[:, 2] < b[2, 1]))
            self.d[k] = (p[~ego], refl[~ego].astype(np.float32))
            while len(self.d) > self.size:
                self.d.popitem(last=False)
        return self.d[k]


class GroundMap:
    """Road height of the drive (hdmap_labeling/output/bev/ground_z.npy, 0.5 m grid, world frame).
    Unobserved cells take the nearest observed height."""

    def __init__(self):
        from scipy import ndimage
        g = json.load(open(os.path.join(C.OUT, "bev", "grid.json")))
        z = np.load(os.path.join(C.OUT, "bev", "ground_z.npy"))
        idx = ndimage.distance_transform_edt(np.isnan(z), return_distances=False, return_indices=True)
        self.z = z[tuple(idx)]
        self.x0, self.y0, self.res = g["x0"], g["y0"], g["res_z"]

    def at(self, xy):
        c = np.clip(((xy[:, 0] - self.x0) / self.res).astype(int), 0, self.z.shape[1] - 1)
        r = np.clip(((xy[:, 1] - self.y0) / self.res).astype(int), 0, self.z.shape[0] - 1)
        return self.z[r, c]


def ground_offset(p, T, ground, ground_calib):
    """Per-point z correction that puts the local road (from the ground map) at the ego road height:
    terrain normalisation for detectors trained on roads at a fixed height below the sensor."""
    w = p @ T[:3, :3].T + T[:3, 3]
    return (w[:, 2] - ground.at(w[:, :2]) + ground_calib) - p[:, 2]


def build_points(k, n_sweeps, poses, ros, cache, z_shift, half_range=54.0, ground=None, ground_calib=None):
    """nuScenes-style input (x right, y forward, z up; intensity; time lag) for scan k.
    With `ground`, z is height above the local road (from the map) + the ego road height."""
    Tk_inv = np.linalg.inv(poses[k])
    chunks = []
    for j in range(k, max(-1, k - n_sweeps), -1):
        p, refl = cache.get(j)
        if j != k:
            T = Tk_inv @ poses[j]
            p = p @ T[:3, :3].T + T[:3, 3]
        if ground is not None:
            p = p.copy()
            p[:, 2] += ground_offset(p, poses[k], ground, ground_calib)
        lag = np.full(len(p), (ros[k] - ros[j]) * 1e-9, np.float32)
        chunks.append(np.column_stack([-p[:, 1], p[:, 0], p[:, 2] + z_shift, refl, lag]).astype(np.float32))
    pts = np.concatenate(chunks)
    m = (np.abs(pts[:, 0]) < half_range) & (np.abs(pts[:, 1]) < half_range) & (pts[:, 2] > -5) & (pts[:, 2] < 3)
    return pts[m]


def boxes_to_calib(res, z_shift):
    """mmdet3d LiDARInstance3DBoxes (nuScenes axes) -> list of dicts in the calibration frame."""
    boxes, scores, labels = res["boxes_3d"], res["scores_3d"].numpy(), res["labels_3d"].numpy()
    if len(scores) == 0:
        return []
    cn = boxes.corners.numpy()  # (N, 8, 3); 0->4 local x edge, 0->3 local y edge, 0->1 z edge
    cc = np.stack([cn[..., 1], -cn[..., 0], cn[..., 2] - z_shift], -1)  # back to x fwd, y left
    vel_n = boxes.tensor[:, 7:9].numpy() if boxes.tensor.shape[1] >= 9 else np.zeros((len(scores), 2))
    out = []
    for i in range(len(scores)):
        c = cc[i]
        ex, ey = c[4] - c[0], c[3] - c[0]
        lx, ly, h = np.linalg.norm(ex), np.linalg.norm(ey), np.linalg.norm(c[1] - c[0])
        ax, L, W = (ex, lx, ly) if lx >= ly else (ey, ly, lx)
        yaw = float(np.arctan2(ax[1], ax[0]))
        v = np.array([vel_n[i, 1], -vel_n[i, 0]])
        if np.linalg.norm(v) > 1.0 and np.dot(v, ax[:2]) < 0:  # point heading along motion
            yaw = float(np.arctan2(-ax[1], -ax[0]))
        out.append(dict(label=CLASSES[labels[i]], score=round(float(scores[i]), 4),
                        center=np.round(c.mean(0), 3).tolist(), size=[round(float(L), 3), round(float(W), 3), round(float(h), 3)],
                        yaw=round(yaw, 4), vel=np.round(v, 3).tolist()))
    return out


def load_config(path, half_range=None, max_voxels=None):
    """mmdet3d config with an optional larger BEV range (+-half_range m) and voxel/pillar cap.

    The CenterPoint backbone and heads are fully convolutional, so a bigger BEV grid runs the same
    weights over more area; it must stay a multiple of voxel size x out_size_factor."""
    from mmcv import Config
    cfg = Config.fromfile(path)
    m = cfg.model
    if half_range:
        vs = m.pts_voxel_layer.voxel_size
        cell = vs[0] * m.pts_bbox_head.bbox_coder.out_size_factor
        assert abs(half_range / cell - round(half_range / cell)) < 1e-6, f"range must be a multiple of {cell} m"
        R = float(half_range)
        pcr = [-R, -R, -5.0, R, R, 3.0]
        n = int(round(2 * R / vs[0]))
        m.pts_voxel_layer.point_cloud_range = pcr
        if "point_cloud_range" in m.pts_voxel_encoder:
            m.pts_voxel_encoder.point_cloud_range = pcr
        if m.pts_middle_encoder.type == "PointPillarsScatter":
            m.pts_middle_encoder.output_shape = (n, n)
        else:
            m.pts_middle_encoder.sparse_shape = [m.pts_middle_encoder.sparse_shape[0], n, n]
        lim = [-R - 10, -R - 10, -10.0, R + 10, R + 10, 10.0]
        m.pts_bbox_head.bbox_coder.pc_range = pcr[:2]
        m.pts_bbox_head.bbox_coder.post_center_range = lim
        m.test_cfg.pts.pc_range = pcr[:2]
        m.test_cfg.pts.post_center_limit_range = lim
        m.train_cfg.pts.point_cloud_range = pcr
        m.train_cfg.pts.grid_size = [n, n, m.train_cfg.pts.grid_size[2]]
    if max_voxels:
        m.pts_voxel_layer.max_voxels = (max_voxels, max_voxels)
    return cfg


def flip_tta(model, pt, meta):
    """CenterPoint double-flip test-time augmentation (heatmaps of 4 flipped copies averaged)."""
    pts, metas = [], []
    for h in (False, True):
        for v in (False, True):
            q = pt.clone()
            if h:
                q[:, 1] = -q[:, 1]
            if v:
                q[:, 0] = -q[:, 0]
            pts.append([q])
            metas.append([dict(meta[0], pcd_horizontal_flip=h, pcd_vertical_flip=v, pcd_scale_factor=1.0)])
    return model.aug_test(pts, metas)[0]["pts_bbox"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), default="voxel",
                    help="voxel: 0.075 m voxels + DCN head (default); pillar: 0.2 m PointPillars")
    ap.add_argument("--reference-ops", action="store_true",
                    help="use mmcv's voxelization and mmdet3d's pure-Python circle NMS (same boxes, much slower)")
    ap.add_argument("--range", type=float, default=None,
                    help="BEV half-width in m (default: the config's, 51.2 pillar / 54 voxel); "
                         "multiple of 0.8 (pillar) or 0.6 (voxel)")
    ap.add_argument("--max-voxels", type=int, default=None, help="voxel/pillar cap at test time "
                    "(default: the config's, 40000 pillar / 120000 voxel)")
    ap.add_argument("--tta", action="store_true", help="double-flip test-time augmentation (4x network cost)")
    ap.add_argument("--ground-normalize", action="store_true",
                    help="feed height above the mapped local road instead of the sensor z (needs the drive's ground map)")
    ap.add_argument("--ckpt", default=None, help="weights to load instead of the nuScenes checkpoint "
                    "(e.g. out/ft/all/model.pth from finetune.py; use its --range 76.8 --max-voxels 200000 --ground-normalize)")
    ap.add_argument("--device", default="cuda:0", help="cpu works for --model pillar (slow; e.g. while the GPU trains)")
    ap.add_argument("--sweeps", type=int, default=10)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--frames", type=str, default=None, help="comma list, overrides start/end/step")
    ap.add_argument("--min-score", type=float, default=0.1)
    ap.add_argument("--out", default=os.path.join(HERE, "out", "dets.jsonl"))
    a = ap.parse_args()

    stub_missing_eval_deps()
    from mmdet3d.apis import init_model
    from mmdet3d.core.bbox import Box3DMode, LiDARInstance3DBoxes

    d = np.load(os.path.join(C.OUT, "poses.npz"))
    poses, ros = d["poses"], d["ros_ns"]
    n = len(poses)
    frames = [int(x) for x in a.frames.split(",")] if a.frames else list(range(a.start, a.end or n, a.step))

    ground = estimate_ground_z(np.linspace(0, n - 1, 15).astype(int))
    z_shift = -NUS_LIDAR_HEIGHT - ground
    print(f"road z in calibration frame {ground:.2f} m -> z shift {z_shift:+.2f} m", flush=True)

    name, cfg, ckpt = MODELS[a.model]
    if a.ckpt:
        ckpt = a.ckpt
        name = f"{name} fine-tuned [{os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))}]"
    model = init_model(load_config(cfg, a.range, a.max_voxels), ckpt, device=a.device)
    sync = torch.cuda.synchronize if a.device.startswith("cuda") else (lambda: None)
    half_range = max(54.0, a.range or 0)
    tag = " ".join(t for t in (f"range {a.range:g}" if a.range else "", f"cap {a.max_voxels}" if a.max_voxels else "",
                               "TTA" if a.tta else "", "ground-norm" if a.ground_normalize else "") if t)
    if tag:
        name = f"{name} [{tag}]"
    model.eval()
    if not a.reference_ops:
        import mmdet3d.models.dense_heads.centerpoint_head as cp_head
        cp_head.circle_nms = fast_circle_nms
        model.pts_voxel_layer = FastHardVoxelization(model.pts_voxel_layer)
    meta = [dict(box_type_3d=LiDARInstance3DBoxes, box_mode_3d=Box3DMode.LIDAR)]
    cache = ScanCache(size=a.sweeps + 4)
    gmap = GroundMap() if a.ground_normalize else None
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t_load = t_net = 0.0
    with open(a.out, "w") as f, torch.no_grad():
        for it, k in enumerate(frames):
            t0 = time.time()
            pts = build_points(k, a.sweeps, poses, ros, cache, z_shift, half_range, gmap, ground)
            pt = torch.from_numpy(pts).to(a.device)
            sync()
            t1 = time.time()
            res = flip_tta(model, pt, meta) if a.tta else model.simple_test([pt], meta)[0]["pts_bbox"]
            sync()
            t2 = time.time()
            if it > 0:  # skip warm-up
                t_load += t1 - t0
                t_net += t2 - t1
            dets = [b for b in boxes_to_calib(res, z_shift) if b["score"] >= a.min_score]
            if gmap is not None and dets:  # back from road-relative z to the sensor frame
                cen = np.array([b["center"] for b in dets])
                off = ground_offset(cen, poses[k], gmap, ground)
                for b, o in zip(dets, off):
                    b["center"][2] = round(b["center"][2] - float(o), 3)
            f.write(json.dumps(dict(model=name, frame=k, ros_ns=int(ros[k]), n_points=len(pts), sweeps=a.sweeps,
                                    infer_ms=round((t2 - t1) * 1e3, 1), dets=dets)) + "\n")
            if it % 100 == 0 or it == len(frames) - 1:
                good = sum(b["score"] >= 0.3 for b in dets)
                print(f"[{it + 1}/{len(frames)}] frame {k}: {len(pts)} pts, {good} dets>=0.3, "
                      f"net {(t2 - t1) * 1e3:.0f} ms", flush=True)
    m = max(1, len(frames) - 1)
    print(f"done: avg load {t_load / m * 1e3:.0f} ms, avg network {t_net / m * 1e3:.0f} ms per frame -> {a.out}")
    json.dump(dict(model=name, cfg=cfg, ckpt=ckpt, range=a.range, max_voxels=a.max_voxels, tta=a.tta,
                   ground_normalize=a.ground_normalize, sweeps=a.sweeps, ground_z=ground, z_shift=z_shift,
                   ego_box=EGO_BOX.tolist(), avg_net_ms=t_net / m * 1e3, frames=len(frames)),
              open(os.path.splitext(a.out)[0] + "_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
