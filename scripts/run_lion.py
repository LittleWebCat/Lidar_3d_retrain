"""Run the pretrained nuScenes LION-Mamba (NeurIPS 2024, official checkpoint) on the OS1-128 recording.

Run with the `lion` conda env:
    /home/adas/miniconda3/envs/lion/bin/python run_lion.py --sweeps 10 --step 2 --out out/lion_s10.jsonl

Uses exactly the same input as run_centerpoint.py (pose-compensated sweeps, nuScenes axes, road
aligned to the nuScenes sensor height), and writes the same JSONL format, so render.py and
summarize.py work on the output unchanged.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_centerpoint import (C, CLASSES, EGO_BOX, NUS_LIDAR_HEIGHT, ScanCache, build_points,  # noqa: E402
                             estimate_ground_z, stub_missing_eval_deps)

# pcdet.datasets imports every dataset's SDK at import time; none are used for inference here.
DATASET_SDKS = ("av2", "lyft_dataset_sdk", "nuscenes", "pandas", "pandaset", "pyquaternion", "shapely",
                "tensorflow", "waymo_open_dataset")

LION = "/home/adas/LION"
CFG = f"{LION}/tools/cfgs/lion_models/lion_mamba_nusc_8x_1f_1x_one_stride_128dim.yaml"
CKPT = f"{LION}/checkpoints/nus_mamba.pth"


def boxes_to_calib(pred, z_shift):
    """OpenPCDet boxes (x,y,z,dx,dy,dz,heading,vx,vy) in nuScenes lidar axes -> calibration frame."""
    b = pred["pred_boxes"].cpu().numpy()
    s = pred["pred_scores"].cpu().numpy()
    lab = pred["pred_labels"].cpu().numpy() - 1  # OpenPCDet labels are 1-based
    out = []
    for i in range(len(s)):
        x, y, z, dx, dy, dz, h = b[i, :7]
        vx, vy = (b[i, 7], b[i, 8]) if b.shape[1] >= 9 else (0.0, 0.0)
        yaw = float(np.arctan2(np.sin(h - np.pi / 2), np.cos(h - np.pi / 2)))  # rotate axes by -90 deg
        out.append(dict(label=CLASSES[lab[i]], score=round(float(s[i]), 4),
                        center=[round(float(y), 3), round(float(-x), 3), round(float(z - z_shift), 3)],
                        size=[round(float(dx), 3), round(float(dy), 3), round(float(dz), 3)],
                        yaw=round(yaw, 4), vel=[round(float(vy), 3), round(float(-vx), 3)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", type=int, default=10)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--frames", type=str, default=None, help="comma list, overrides start/end/step")
    ap.add_argument("--min-score", type=float, default=0.1)
    ap.add_argument("--out", default=os.path.join(HERE, "out", "lion_s10.jsonl"))
    a = ap.parse_args()

    os.chdir(f"{LION}/tools")  # LION configs use paths relative to tools/
    sys.path.insert(0, LION)
    stub_missing_eval_deps(DATASET_SDKS)
    # pcdet/datasets/__init__.py imports every dataset loader (Argoverse 2 needs kornia + TorchScript,
    # Waymo needs TensorFlow, ...). Register the package without running it; only DatasetTemplate is used.
    import types

    import pcdet
    pkg = types.ModuleType("pcdet.datasets")
    pkg.__path__ = [os.path.join(LION, "pcdet", "datasets")]
    sys.modules["pcdet.datasets"] = pkg
    pcdet.datasets = pkg
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets.dataset import DatasetTemplate
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils

    cfg_from_yaml_file(CFG, cfg)
    logger = common_utils.create_logger()
    ds = DatasetTemplate(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
                         root_path=Path(HERE), logger=logger)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds)
    model.load_params_from_file(filename=CKPT, logger=logger, to_cpu=True)
    model.cuda().eval()

    d = np.load(os.path.join(C.OUT, "poses.npz"))
    poses, ros = d["poses"], d["ros_ns"]
    n = len(poses)
    frames = [int(x) for x in a.frames.split(",")] if a.frames else list(range(a.start, a.end or n, a.step))
    ground = estimate_ground_z(np.linspace(0, n - 1, 15).astype(int))
    z_shift = -NUS_LIDAR_HEIGHT - ground
    print(f"road z in calibration frame {ground:.2f} m -> z shift {z_shift:+.2f} m", flush=True)

    cache = ScanCache(size=a.sweeps + 4)
    out_path = os.path.abspath(os.path.join(HERE, a.out) if not os.path.isabs(a.out) else a.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    t_load = t_net = 0.0
    with open(out_path, "w") as f, torch.no_grad():
        for it, k in enumerate(frames):
            t0 = time.time()
            pts = build_points(k, a.sweeps, poses, ros, cache, z_shift)
            data = ds.prepare_data(data_dict={"points": pts, "frame_id": k})
            data = ds.collate_batch([data])
            load_data_to_gpu(data)
            torch.cuda.synchronize()
            t1 = time.time()
            pred = model(data)[0][0]
            torch.cuda.synchronize()
            t2 = time.time()
            if it > 0:
                t_load += t1 - t0
                t_net += t2 - t1
            dets = [b for b in boxes_to_calib(pred, z_shift) if b["score"] >= a.min_score]
            f.write(json.dumps(dict(frame=k, ros_ns=int(ros[k]), n_points=len(pts), sweeps=a.sweeps,
                                    infer_ms=round((t2 - t1) * 1e3, 1), model="LION-Mamba (nuScenes)",
                                    dets=dets)) + "\n")
            if it % 100 == 0 or it == len(frames) - 1:
                good = sum(b["score"] >= 0.3 for b in dets)
                print(f"[{it + 1}/{len(frames)}] frame {k}: {len(pts)} pts, {good} dets>=0.3, "
                      f"net {(t2 - t1) * 1e3:.0f} ms", flush=True)
    m = max(1, len(frames) - 1)
    print(f"done: avg load {t_load / m * 1e3:.0f} ms, avg network {t_net / m * 1e3:.0f} ms per frame -> {out_path}")
    json.dump(dict(cfg=CFG, ckpt=CKPT, sweeps=a.sweeps, ground_z=ground, z_shift=z_shift,
                   ego_box=EGO_BOX.tolist(), avg_net_ms=t_net / m * 1e3, frames=len(frames)),
              open(os.path.splitext(out_path)[0] + "_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
