"""Fine-tune CenterPoint-PointPillars (nuScenes weights) on this recording with offboard pseudo-labels
(pseudo_labels.py), at the tuned inference settings: +-76.8 m BEV, 200k pillar cap, ground-normalised z.

    /home/adas/miniconda3/envs/open-mmlab/bin/python finetune.py --holdout 0,1 --out out/ft/fold01
    ... --holdout none --out out/ft/all          # every scan (the model to use on other drives)

--holdout: HD-map intersection ids to keep out of training. Every scan with the ego car within
--exclude-radius of a held-out intersection is dropped, so the held-out passes (ego within 60 m)
test the model on junctions it has never seen.

Label boxes with < 5 LiDAR points in the 10-sweep input are turned into ignore boxes.
Loss: the standard CenterHead loss, except that the heatmap (object / background) loss is switched
off around "ignore" boxes (uncertain teacher boxes), for pedestrian / cyclist / barrier / cone heads
outside the area LION covers (|x|,|y| < 50 m), and for every head outside the teacher's +-75 m square.

Writes <out>/model.pth (loadable with run_centerpoint.py --ckpt), <out>/train_log.jsonl, <out>/split.json.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_centerpoint import (C, CLASSES, MODELS, NUS_LIDAR_HEIGHT, FastHardVoxelization, GroundMap,  # noqa: E402
                             ScanCache, build_points, estimate_ground_z, ground_offset, load_config,
                             stub_missing_eval_deps)

RANGE = 76.8
LABEL_COV = 75.0    # teacher boxes exist inside this square (tuned voxel model: +-75.6 m)
SMALL_COV = 50.0    # small-object labels come from LION only: trusted inside this square
GROUP_TASKS = {"veh": (0, 1, 2), "barrier": (3,), "cyc": (4,), "ped": (5,), "cone": (5,)}
GROUP = {"car": "veh", "truck": "veh", "bus": "veh", "trailer": "veh", "construction_vehicle": "veh",
         "pedestrian": "ped", "bicycle": "cyc", "motorcycle": "cyc", "barrier": "barrier", "traffic_cone": "cone"}


MIN_PTS = 5         # label boxes with fewer LiDAR points (10-sweep cloud, box grown 0.3 m) become ignore boxes


def points_in_boxes(pts, boxes, grow=0.3):
    """Number of points inside each nuScenes-format box row (bottom z, (w, l, h), yaw = -heading - pi/2)."""
    n = np.zeros(len(boxes), np.int64)
    for i, b in enumerate(boxes):
        r = max(b[3], b[4]) / 2 + grow
        m = (np.abs(pts[:, 0] - b[0]) < r) & (np.abs(pts[:, 1] - b[1]) < r)
        q = pts[m]
        h = -b[6] - np.pi / 2  # heading of the length axis
        dx, dy = q[:, 0] - b[0], q[:, 1] - b[1]
        lx = dx * np.cos(h) + dy * np.sin(h)
        ly = -dx * np.sin(h) + dy * np.cos(h)
        n[i] = int(((np.abs(lx) < b[4] / 2 + grow) & (np.abs(ly) < b[3] / 2 + grow) & (q[:, 2] > b[2] - grow)
                    & (q[:, 2] < b[2] + b[5] + grow)).sum())
    return n


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def to_nus(bs, z_shift, offs):
    """Calibration-frame box dicts -> mmdet3d 0.17 LiDARInstance3DBoxes rows (nuScenes axes, bottom z,
    (w, l, h), yaw = -heading - pi, vx, vy); z in the ground-normalised frame (+ offs)."""
    rows = []
    for b, o in zip(bs, offs):
        x, y, z = b["center"]
        L, W, H = b["size"]
        v = b.get("vel", [0.0, 0.0])
        rows.append([-y, x, z + o - H / 2 + z_shift, W, L, H, float(wrap(-b["yaw"] - np.pi)), -v[1], v[0]])
    return np.array(rows, np.float32).reshape(-1, 9)


class DriveSet(torch.utils.data.Dataset):
    def __init__(self, frames, labels, poses, ros, z_shift, ground_z, augment, sweeps=10):
        self.frames, self.labels, self.poses, self.ros = frames, labels, poses, ros
        self.z_shift, self.ground_z, self.augment, self.sweeps = z_shift, ground_z, augment, sweeps
        self.cache = self.gmap = None

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        if self.cache is None:  # per worker
            self.cache, self.gmap = ScanCache(size=24), GroundMap()
        k = self.frames[i]
        pts = build_points(k, self.sweeps, self.poses, self.ros, self.cache, self.z_shift, RANGE * 1.3,
                           self.gmap, self.ground_z)
        lab = self.labels[k]
        out = {}
        for key in ("boxes", "ignore"):
            bs = lab[key]
            offs = ground_offset(np.array([b["center"] for b in bs]).reshape(-1, 3), self.poses[k], self.gmap,
                                 self.ground_z) if bs else []
            out[key] = to_nus(bs, self.z_shift, offs)
            out[key + "_lab"] = np.array([CLASSES.index(b["label"]) for b in bs], np.int64)
        gt, ig = out["boxes"], out["ignore"]
        gl, il = out["boxes_lab"], out["ignore_lab"]
        if len(gt):  # boxes the LiDAR cannot see now (occluded, or interpolated through a gap) -> ignore
            few = points_in_boxes(pts, gt) < MIN_PTS
            ig, il = np.concatenate([ig, gt[few]]), np.concatenate([il, gl[few]])
            gt, gl = gt[~few], gl[~few]
        sq = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], np.float32)
        cov_small, cov_all = sq * SMALL_COV, sq * LABEL_COV
        if self.augment:
            rng = np.random
            if rng.rand() < 0.5:  # flip y (mmdet3d "horizontal")
                for a in (pts, gt, ig):
                    a[:, 1] = -a[:, 1]
                for a in (gt, ig):
                    a[:, 6] = wrap(-a[:, 6] + np.pi)
                    a[:, 8] = -a[:, 8]
            if rng.rand() < 0.5:  # flip x ("vertical")
                for a in (pts, gt, ig):
                    a[:, 0] = -a[:, 0]
                for a in (gt, ig):
                    a[:, 6] = wrap(-a[:, 6])
                    a[:, 7] = -a[:, 7]
            ang = rng.uniform(-0.3925, 0.3925)
            s = rng.uniform(0.95, 1.05)
            c, si = math.cos(ang), math.sin(ang)
            R = np.array([[c, -si], [si, c]], np.float32)
            pts[:, :2] = pts[:, :2] @ R.T
            pts[:, :3] *= s
            for a in (gt, ig):
                a[:, :2] = a[:, :2] @ R.T
                a[:, 7:9] = a[:, 7:9] @ R.T
                a[:, 6] = wrap(a[:, 6] - ang)
                a[:, :6] *= s
                a[:, 7:9] *= s
            cov_small, cov_all = (cov_small @ R.T) * s, (cov_all @ R.T) * s
            pts = pts[np.random.permutation(len(pts))]
        m = (np.abs(pts[:, 0]) < RANGE) & (np.abs(pts[:, 1]) < RANGE)
        return dict(frame=k, pts=pts[m], gt=gt, gt_lab=gl, ig=ig, ig_lab=il,
                    cov_small=cov_small, cov_all=cov_all)


def inside(poly, xy):
    """xy (N,2) inside convex polygon poly (4,2), either winding."""
    d = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        d.append((b[0] - a[0]) * (xy[:, 1] - a[1]) - (b[1] - a[1]) * (xy[:, 0] - a[0]))
    d = torch.stack(d, 1)
    return (d >= 0).all(1) | (d <= 0).all(1)


def patch_loss(head, cfg_train):
    """CenterHead.loss with a per-pixel weight on the heatmap loss (see module docstring)."""
    from mmdet3d.core import gaussian_radius
    from mmdet3d.models.utils import clip_sigmoid
    cell = cfg_train["voxel_size"][0] * cfg_train["out_size_factor"]
    fm = int(round(2 * RANGE / cell))
    ctr = -RANGE + (torch.arange(fm, dtype=torch.float32) + 0.5) * cell
    gy, gx = torch.meshgrid(ctr, ctr)
    grid_xy = torch.stack([gx.reshape(-1), gy.reshape(-1)], 1)  # row-major (y, x) like the heatmap
    task_of = {}
    for t, names in enumerate(head.class_names):
        for n in names:
            task_of[n] = t

    def weights(task_id, tgt):
        W = torch.ones_like(tgt)
        for b, info in enumerate(head._ign):
            for box, lab in zip(info["ig"], info["ig_lab"]):
                tasks = GROUP_TASKS[GROUP[CLASSES[lab]]]
                if task_id not in tasks:
                    continue
                cx, cy = (box[0] + RANGE) / cell, (box[1] + RANGE) / cell
                r = max(cfg_train["min_radius"], int(gaussian_radius((torch.tensor(box[4] / cell), torch.tensor(box[3] / cell)),
                                                                      min_overlap=cfg_train["gaussian_overlap"]))) + 1
                x0, x1 = max(0, int(cx) - r), min(fm, int(cx) + r + 1)
                y0, y1 = max(0, int(cy) - r), min(fm, int(cy) + r + 1)
                if x0 < x1 and y0 < y1:
                    W[b, :, y0:y1, x0:x1] = 0
            keep = inside(torch.from_numpy(info["cov_all"]), grid_xy)
            if task_id >= 3:
                keep &= inside(torch.from_numpy(info["cov_small"]), grid_xy)
            W[b, :, ~keep.view(fm, fm).to(W.device)] = 0
        W[tgt > 0] = 1
        return W

    def loss(gt_bboxes_3d, gt_labels_3d, preds_dicts, **kwargs):
        heatmaps, anno_boxes, inds, masks = head.get_targets(gt_bboxes_3d, gt_labels_3d)
        out = {}
        for task_id, preds_dict in enumerate(preds_dicts):
            hm = clip_sigmoid(preds_dict[0]["heatmap"])
            tgt = heatmaps[task_id]
            num_pos = tgt.eq(1).float().sum().item()
            out[f"task{task_id}.loss_heatmap"] = head.loss_cls(hm, tgt, weight=weights(task_id, tgt),
                                                                avg_factor=max(num_pos, 1))
            anno = torch.cat((preds_dict[0]["reg"], preds_dict[0]["height"], preds_dict[0]["dim"],
                              preds_dict[0]["rot"], preds_dict[0]["vel"]), dim=1)
            target_box = anno_boxes[task_id]
            num = masks[task_id].float().sum()
            pred = anno.permute(0, 2, 3, 1).contiguous()
            pred = head._gather_feat(pred.view(pred.size(0), -1, pred.size(3)), inds[task_id])
            mask = masks[task_id].unsqueeze(2).expand_as(target_box).float()
            mask *= (~torch.isnan(target_box)).float()
            bw = mask * mask.new_tensor(cfg_train["code_weights"])
            out[f"task{task_id}.loss_bbox"] = head.loss_bbox(pred, target_box, bw, avg_factor=(num + 1e-4))
        return out

    head.loss = loss


def collate(batch):
    return batch


def split(labels_frames, P, holdout, exclude_radius, window=60.0):
    m = json.load(open(os.path.join(C.OUT, "hdmap_refined.json")))
    cen = {int(it["id"]): np.array(it["polygon"])[:, :2].mean(0) for it in m["intersections"]}
    ego = P[:, :2, 3]
    train, test = [], []
    for k in labels_frames:
        d = [np.linalg.norm(ego[k] - cen[i]) for i in holdout]
        if not d or min(d) >= exclude_radius:
            train.append(k)
        elif min(d) < window:
            test.append(k)
    return train, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=os.path.join(HERE, "out", "pseudo", "labels.jsonl"))
    ap.add_argument("--holdout", default="none", help="comma list of intersection ids, or none")
    ap.add_argument("--exclude-radius", type=float, default=100.0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-iters", type=int, default=None, help="stop early (speed test)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    stub_missing_eval_deps()
    from mmcv.runner import load_checkpoint
    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    from mmdet3d.models import build_model

    d = np.load(os.path.join(C.OUT, "poses.npz"))
    poses, ros = d["poses"], d["ros_ns"]
    n = len(poses)
    ground = estimate_ground_z(np.linspace(0, n - 1, 15).astype(int))
    z_shift = -NUS_LIDAR_HEIGHT - ground
    labels = {r["frame"]: r for r in map(json.loads, open(a.labels))}
    hold = [] if a.holdout == "none" else [int(x) for x in a.holdout.split(",")]
    train, test = split(sorted(labels), poses, hold, a.exclude_radius)
    json.dump(dict(holdout=hold, exclude_radius=a.exclude_radius, train=train, test=test),
              open(os.path.join(a.out, "split.json"), "w"))
    print(f"holdout {hold}: {len(train)} training scans, {len(test)} held-out test scans", flush=True)

    _, cfg_path, ckpt = MODELS["pillar"]
    cfg = load_config(cfg_path, RANGE, 200000)
    model = build_model(cfg.model)
    load_checkpoint(model, ckpt, map_location="cpu", logger=None)
    model.pts_voxel_layer = FastHardVoxelization(model.pts_voxel_layer)
    head = model.pts_bbox_head
    patch_loss(head, cfg.model.train_cfg.pts)
    model.cuda().train()

    ds = DriveSet(train, labels, poses, ros, z_shift, ground, augment=True)
    g = torch.Generator()
    g.manual_seed(0)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, collate_fn=collate,
                                     drop_last=True, persistent_workers=True, generator=g,
                                     worker_init_fn=lambda w: np.random.seed(1000 + w + int(time.time()) % 1000))
    total = a.epochs * len(dl) if a.max_iters is None else a.max_iters
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: min(1.0, (it + 1) / a.warmup) * 0.5 *
                                              (1 + math.cos(math.pi * min(it, total) / total)) + 1e-3)
    log = open(os.path.join(a.out, "train_log.jsonl"), "w")
    it, t0, run = 0, time.time(), {}
    done = False
    for ep in range(a.epochs):
        for batch in dl:
            pts = [torch.from_numpy(b["pts"]).cuda(non_blocking=True) for b in batch]
            gt = [LiDARInstance3DBoxes(torch.from_numpy(b["gt"]).cuda(), box_dim=9) for b in batch]
            gl = [torch.from_numpy(b["gt_lab"]).cuda() for b in batch]
            head._ign = [dict(ig=b["ig"], ig_lab=b["ig_lab"], cov_small=b["cov_small"], cov_all=b["cov_all"])
                         for b in batch]
            losses = model.forward_train(points=pts, img_metas=[{} for _ in batch], gt_bboxes_3d=gt, gt_labels_3d=gl)
            loss = sum(losses.values())
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 35)
            opt.step()
            sched.step()
            it += 1
            for k, v in losses.items():
                run[k] = run.get(k, 0) + float(v)
            run["loss"] = run.get("loss", 0) + float(loss)
            if it % 50 == 0 or it == total:
                m = {k: round(v / 50, 4) for k, v in run.items()}
                rec = dict(it=it, epoch=ep, lr=opt.param_groups[0]["lr"], grad_norm=round(float(gn), 2),
                           s_per_it=round((time.time() - t0) / it, 3), **m)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"it {it}/{total} ep {ep} loss {m['loss']:.3f} hm {sum(v for k, v in m.items() if 'heatmap' in k):.3f} "
                      f"lr {rec['lr']:.2e} {rec['s_per_it']:.2f} s/it, eta {(total - it) * rec['s_per_it'] / 60:.0f} min",
                      flush=True)
                run = {}
            if it >= total:
                done = True
                break
        if done:
            break
    sd = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save(dict(state_dict=sd, meta=dict(CLASSES=CLASSES, holdout=hold, iters=it, epochs=a.epochs, lr=a.lr,
                                             range=RANGE, max_voxels=200000, ground_normalize=True,
                                             labels=os.path.abspath(a.labels))),
               os.path.join(a.out, "model.pth"))
    print("saved", os.path.join(a.out, "model.pth"), f"after {it} iterations, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
