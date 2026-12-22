# LiDAR 3D Detection Retraining: CenterPoint-PointPillars on an Ouster OS1-128

This repo fine-tunes a nuScenes **CenterPoint-PointPillars** model on our own Ouster OS1-128 drive, with no hand
labels. The goal is better detection of far traffic at intersections (oncoming lanes and both lanes of
T-junctions) while keeping pillar-model speed (~20 ms per scan on an RTX 4080).

## Results

Each of the 5 intersections was scored by a model that never trained on it (3-fold cross-validation). The camera
reference is YOLO11x boxes lifted to 3D with the LiDAR.

| | Stock + range/ground fixes @0.4 | **Fine-tuned @0.5** |
|---|---|---|
| Boxes confirmed by camera (precision) | 89.3% | 89.0% |
| Recall, all travel lanes | 84.4% | 85.7% |
| Recall, vehicles 50 m+ | 50.7% | **73.9%** |
| Recall, 4-way oncoming far leg | 62.6% | **76.8%** |
| Recall, T-junction lanes | 91.1% | **99.1%** |
| False bus / trailer boxes | 85 / 346 | 0 / 1 |
| Box kept from one scan to the next | 95.4% | 97.8% |

Precision is the same, far recall is much higher, and the fake large-vehicle classes are gone.

**Weak spots:** cyclists score lower; objects inside the intersection at 0–20 m are found 95% of the time vs 100%;
one long crossing flatbed truck scored 0.14–0.64. Everything was trained and tested on a single 3.6-minute drive.

![comparison](results/figures/P-tuned_P-finetuned-blend_LION_002204.jpg)

## Pipeline

```
1. Baseline fixes   run_centerpoint.py   range ±76.8 m, 200k pillars, ground-normalized z
2. Pseudo-labels    pseudo_labels.py     LION + CenterPoint-voxel boxes -> world tracks -> labels + ignore boxes
3. Fine-tune        finetune.py          ignore-aware heatmap loss, 10 epochs
4. Weight blend     wise_ft.py           0.5 x fine-tuned + 0.5 x nuScenes (WiSE-FT)
5. Evaluate         cv_eval.py           3 folds held out by intersection
6. Deploy           deploy/              PyTorch + ONNX/TensorRT package (Jetson Thor)
```

**1. Baseline fixes (no training).** At intersections, oncoming and cross-street cars are often 50–75 m away,
past the stock ±51.2 m grid. Three changes help:

- Widen the grid to ±76.8 m.
- Raise the pillar cap from 40k to 200k, so far pillars are not dropped.
- Feed each point's height above the *local* road (from the drive's road-height map), so far roads that sit 1 m
  higher or lower look flat.

These raised far-leg oncoming recall from 50% to 73%. This version is the "stock + fixes" baseline above.

**2. Pseudo-labels.** Two teachers run offline over every scan: LION-Mamba (most accurate, ±50 m) and the tuned
CenterPoint-voxel model (to ±75 m).

- **Tracking:** their boxes are fused, then tracked in world coordinates using the drive's poses.
- **Confirming a track:** inside LION's range it needs LION support. Beyond it, a vehicle track needs at least 8
  hits and a peak score of 0.5 or more.
- **Box shape:** each track gets its median size and one heading (or the motion direction when moving), and gaps
  are filled.
- **Ignore boxes:** uncertain boxes and boxes with fewer than 5 LiDAR points become *ignore* regions.
- **Totals:** 651 tracks, about 23 label boxes and 39 ignore boxes per scan.

**3. Fine-tune.** The standard CenterHead loss is used, except that the heatmap loss is turned off in three places:

- around ignore boxes,
- for small classes outside ±50 m,
- for every class outside ±75 m.

Training settings:

| Setting | Value |
|---|---|
| Augmentation | flips, ±22.5° rotation, 0.95–1.05 scale |
| Optimizer | AdamW, lr 2e-4, 300-step warmup, cosine decay |
| Schedule | batch 4, 10 epochs, about 45 min on the 4080 |

**4. Weight blend.** The full fine-tune forgot rare vehicles the short drive lacks; it missed a crossing flatbed
truck at 15 m. Averaging its weights 50/50 with the nuScenes weights keeps most of the gain and restores the
original model's breadth.

**5. Evaluation.** Folds hold out intersections {0,1}, {2} and {3,4}. Every scan within 100 m of a held-out
intersection is dropped from that fold's training data. Three checks were used:

- LION tracks as reference, scored per map zone (`intersection_eval.py`).
- Camera YOLO11x as an independent reference (`cam_ref.py`, `threshold_sweep.py`).
- A hand audit of far boxes the camera could not confirm (`audit_far.py`).

Thresholds are compared at matched precision.

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | all training / evaluation / visualization scripts (descriptions below) |
| `results/` | held-out evaluation tables, threshold sweep, training log, figures |
| `deploy/` | exported model: plain-PyTorch code, weights, ONNX, sample clip, test runner. See [deploy/README.md](deploy/README.md) |

| Script | Purpose |
|---|---|
| `run_centerpoint.py` | inference (mmdet3d 0.17), fast voxelization / NMS, `--range --max-voxels --ground-normalize --ckpt` |
| `run_lion.py` | LION-Mamba teacher inference |
| `pseudo_labels.py` | teacher fusion, world tracking, label and ignore boxes |
| `finetune.py` | fine-tuning with the ignore-aware loss, `--holdout` for cross-validation |
| `wise_ft.py` | weight blend with the nuScenes checkpoint |
| `cv_eval.py` | runs folds on held-out scans, merges, runs all checks |
| `intersection_eval.py`, `cam_ref.py`, `threshold_sweep.py`, `audit_far.py` | evaluation |
| `compare.py`, `compare_video.py`, `render.py` | side-by-side images / videos |
| `make_thor_package.py` | builds `deploy/` and checks it against mmdet3d |

## Usage

The training and evaluation scripts need **mmdetection3d 0.17.1** (torch 1.9, CUDA 11.1). LION needs its own env.
Paths to the recording and conda envs are set at the top of the scripts; edit them for your machine.

```bash
python pseudo_labels.py --lion out/lion_s10.jsonl --aux out/cp_voxel_tuned_s10.jsonl --out out/pseudo/labels.jsonl
python finetune.py --labels out/pseudo/labels.jsonl --holdout none --epochs 10 --out out/ft/all
python wise_ft.py out/ft/all/model.pth 0.5 out/ft/all_wise05/model.pth
python run_centerpoint.py --model pillar --ckpt out/ft/all_wise05/model.pth \
    --range 76.8 --max-voxels 200000 --ground-normalize --out out/dets.jsonl     # use score >= 0.5
```

The deployable model (`deploy/`) needs only PyTorch, or TensorRT. Its outputs match the mmdet3d model
(1194/1194 boxes) and its ONNX matches PyTorch.

| Precision | Total per scan, RTX 4080 SUPER |
|---|---|
| FP32 | 19.5 ms |
| FP16 | 16.4 ms |

```bash
cd deploy && python run.py --backend torch      # or --backend trt on Jetson Thor
```

## Limitations

- **Small data:** one drive (4373 scans, ~1 km); the gains need confirming on new recordings.
- **Road-height map:** ground normalization uses a road-height map of the drive. A car without one can feed raw z
  (`--no-ground-normalize`), but that is not evaluated.
- **TensorRT:** the export has not been run on TensorRT yet.
