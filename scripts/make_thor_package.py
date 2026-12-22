"""Fill export/centerpoint_pillar_ft/ (the Thor test package) and check it against mmdet3d.

    /home/adas/miniconda3/envs/open-mmlab/bin/python make_thor_package.py [--ckpt out/ft/all_wise05/model.pth]

Writes into the package:
  weights/centerpoint_pillar_ft_wise05.pth   plain state_dict (+ weights/model_info.json)
  samples/clip.npz                           raw scans (sensor frame, ego returns removed, with the map-based
                                             ground-normalised z), poses and stamps for --n target scans
  samples/reference_mmdet3d.jsonl            boxes from the mmdet3d model on exactly the package's input
and checks that the package's plain-PyTorch model (centerpoint_pillar.py) gives the same head maps and boxes.
Runs on the CPU unless --device is given (the GPU may be busy with another training job).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "export", "centerpoint_pillar_ft")
sys.path.insert(0, HERE)
sys.path.insert(0, PKG)
from run_centerpoint import (MODELS, NUS_LIDAR_HEIGHT, C, FastHardVoxelization, GroundMap, ScanCache,  # noqa: E402
                             boxes_to_calib, build_points, estimate_ground_z, fast_circle_nms, ground_offset,
                             load_config, stub_missing_eval_deps)
import centerpoint_pillar as CP  # noqa: E402


def match(ref, got, tol=0.02):
    """Pairs each reference box with a same-label box within tol m; returns (matched, max score diff,
    max centre/size diff, max yaw diff)."""
    used, n, ds, dc, dy = set(), 0, 0.0, 0.0, 0.0
    for r in ref:
        best = None
        for j, g in enumerate(got):
            if j in used or g["label"] != r["label"]:
                continue
            d = float(np.abs(np.subtract(g["center"], r["center"])).max())
            if d < tol and (best is None or d < best[1]):
                best = (j, d)
        if best is None:
            continue
        j = best[0]
        used.add(j)
        g = got[j]
        n += 1
        ds = max(ds, abs(g["score"] - r["score"]))
        dc = max(dc, best[1], float(np.abs(np.subtract(g["size"], r["size"])).max()))
        a = abs((g["yaw"] - r["yaw"] + np.pi) % (2 * np.pi) - np.pi)
        if a > 1e-3:
            print(f"   yaw differs by {a:.3f} rad: {r['label']} size {r['size']} vs {g['size']} score {r['score']}")
        if abs(r["size"][0] - r["size"][1]) > 0.01:  # a square box has no defined long axis
            dy = max(dy, a)
    return n, ds, dc, dy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "out", "ft", "all_wise05", "model.pth"))
    ap.add_argument("--start", type=int, default=2200, help="first target scan (intersection 3: cyclist, far traffic)")
    ap.add_argument("--n", type=int, default=20, help="target scans (20 = 1 s)")
    ap.add_argument("--sweeps", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    os.makedirs(os.path.join(PKG, "weights"), exist_ok=True)
    os.makedirs(os.path.join(PKG, "samples"), exist_ok=True)

    # 1. plain weights
    ck = torch.load(a.ckpt, map_location="cpu")
    wpath = os.path.join(PKG, "weights", "centerpoint_pillar_ft_wise05.pth")
    torch.save({k: v for k, v in ck["state_dict"].items()}, wpath)
    meta = dict(ck["meta"])
    meta.update(source_checkpoint=os.path.abspath(a.ckpt), half_range=CP.HALF_RANGE, voxel=CP.VOXEL,
                max_points=CP.MAX_POINTS, max_pillars=CP.MAX_PILLARS, grid=CP.GRID, classes=CP.CLASSES,
                tasks=CP.TASKS, recommended_score_threshold=0.5)
    json.dump(meta, open(os.path.join(PKG, "weights", "model_info.json"), "w"), indent=1)
    print("wrote", wpath)

    # 2. sample clip
    d = np.load(os.path.join(C.OUT, "poses.npz"))
    poses, ros = d["poses"], d["ros_ns"]
    ground = estimate_ground_z(np.linspace(0, len(poses) - 1, 15).astype(int))
    z_shift = -NUS_LIDAR_HEIGHT - ground
    gmap = GroundMap()
    cache = ScanCache(size=a.sweeps + a.n + 4)
    raw = list(range(a.start - a.sweeps + 1, a.start + a.n))
    xyz, inten, zn, cnt = [], [], [], []
    for j in raw:
        p, refl = cache.get(j)
        xyz.append(p.astype(np.float32))
        inten.append(refl.astype(np.float32))
        zn.append((p[:, 2] + ground_offset(p, poses[j], gmap, ground)).astype(np.float32))
        cnt.append(len(p))
    clip = os.path.join(PKG, "samples", "clip.npz")
    np.savez_compressed(clip, frames=np.array(raw), targets=np.arange(a.start, a.start + a.n), poses=poses[raw],
                        stamps_ns=ros[raw], counts=np.array(cnt), xyz=np.concatenate(xyz),
                        intensity=np.concatenate(inten), z_norm=np.concatenate(zn), z_shift=np.float64(z_shift),
                        ground_z=np.float64(ground), sweeps=np.int64(a.sweeps))
    print(f"wrote {clip} ({os.path.getsize(clip) / 1e6:.1f} MB): {len(raw)} raw scans, {a.n} targets, "
          f"z_shift {z_shift:+.3f}, intensity {np.concatenate(inten).min():.0f}..{np.concatenate(inten).max():.0f}")

    # the package's input builder vs run_centerpoint.build_points (map lookups done in a different frame)
    scans = [dict(xyz=x, intensity=i, z_norm=z) for x, i, z in zip(xyz, inten, zn)]
    loc = {f: i for i, f in enumerate(raw)}
    k0 = loc[a.start]
    pk = CP.build_input(scans, poses[raw], ros[raw], k0, z_shift, a.sweeps, ground_normalize=True)
    pr = build_points(a.start, a.sweeps, poses, ros, cache, z_shift, CP.HALF_RANGE, gmap, ground)
    dz = np.abs(pk[:, 2] - pr[:, 2]) if len(pk) == len(pr) else None
    print(f"input check scan {a.start}: {len(pk)} vs {len(pr)} points"
          + (f", xy max diff {np.abs(pk[:, :2] - pr[:, :2]).max():.2e} m, z diff > 1 cm on "
             f"{(dz > 0.01).sum()} points (map cell edges)" if dz is not None else ""))

    # 3. mmdet3d reference vs plain PyTorch
    stub_missing_eval_deps()
    from mmdet3d.apis import init_model
    from mmdet3d.core.bbox import Box3DMode, LiDARInstance3DBoxes
    import mmdet3d.models.dense_heads.centerpoint_head as cp_head
    cp_head.circle_nms = fast_circle_nms
    ref = init_model(load_config(MODELS["pillar"][1], CP.HALF_RANGE, CP.MAX_PILLARS), a.ckpt, device=a.device).eval()
    ref.pts_voxel_layer = FastHardVoxelization(ref.pts_voxel_layer)
    heads = {}
    ref.pts_bbox_head.register_forward_hook(lambda m, i, o: heads.update(o=o))
    mm_meta = [dict(box_type_3d=LiDARInstance3DBoxes, box_mode_3d=Box3DMode.LIDAR)]
    net = CP.CenterPointPillar().load(wpath).to(a.device)
    vox = CP.Voxelizer()
    out = open(os.path.join(PKG, "samples", "reference_mmdet3d.jsonl"), "w")
    worst = dict(head=0.0, ds=0.0, dc=0.0, dy=0.0)
    tot_ref = tot_match = tot_got = 0
    with torch.no_grad():
        for k in range(a.start, a.start + a.n):
            pts = CP.build_input(scans, poses[raw], ros[raw], loc[k], z_shift, a.sweeps, ground_normalize=True)
            pt = torch.from_numpy(pts).to(a.device)
            t0 = time.time()
            res = ref.simple_test([pt], mm_meta)[0]["pts_bbox"]
            t1 = time.time()
            dref = [b for b in boxes_to_calib(res, z_shift) if b["score"] >= CP.SCORE_THR]
            o = heads["o"]
            mm = (torch.cat([t[0]["heatmap"] for t in o], 1).sigmoid(), torch.cat([t[0]["reg"] for t in o], 1),
                  torch.cat([t[0]["height"] for t in o], 1), torch.cat([t[0]["dim"] for t in o], 1),
                  torch.cat([t[0]["rot"] for t in o], 1), torch.cat([t[0]["vel"] for t in o], 1))
            v, npt, co = vox(pt)
            outs = net(v, npt, co)
            got = CP.to_sensor_frame(*CP.decode(outs), z_shift)
            worst["head"] = max(worst["head"], max(float((x - y).abs().max() / y.abs().max()) for x, y in zip(outs, mm)))
            n, ds, dc, dy = match(dref, got)
            worst["ds"], worst["dc"], worst["dy"] = max(worst["ds"], ds), max(worst["dc"], dc), max(worst["dy"], dy)
            tot_ref, tot_match, tot_got = tot_ref + len(dref), tot_match + n, tot_got + len(got)
            out.write(json.dumps(dict(frame=int(k), n_points=len(pts), n_pillars=int(len(v)), dets=dref)) + "\n")
            print(f"scan {k}: {len(pts)} pts, {len(v)} pillars, mmdet3d {len(dref)} boxes ({(t1 - t0) * 1e3:.0f} ms), "
                  f"plain {len(got)}, matched {n}", flush=True)
    out.close()
    print(f"\nplain PyTorch vs mmdet3d over {a.n} scans: {tot_match}/{tot_ref} reference boxes matched "
          f"({tot_got} plain boxes); max head-map diff {worst['head']:.2e} (relative), max score diff {worst['ds']:.2e}, "
          f"max centre/size diff {worst['dc']:.2e} m, max yaw diff {worst['dy']:.2e} rad (non-square boxes)")


if __name__ == "__main__":
    main()
