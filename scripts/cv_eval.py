"""Score the fine-tuned PointPillars folds on the intersections each fold never saw.

    python3 cv_eval.py out/ft/fold01 out/ft/fold2 out/ft/fold34 [--out out/ft/cv] \
        [--variant P-finetuned= P-ft-blend0.5=_wise05]

For every fold: runs the fold's model on its held-out scans (split.json "test": ego within 60 m of a
held-out intersection) unless <fold>/heldout.jsonl exists, then merges all folds into one run that
covers every intersection with a model that was not trained there. Baselines are cut to the same
scans, and the three checks used before are run on all of them:
    intersection_eval.py   LION-track reference, by map zone      -> <out>/intersections.json
    cam_ref.py eval        camera (YOLO11x) reference + precision -> <out>/cam_eval.json
    compare.py             counts, temporal consistency, agreement -> <out>/compare_*.json
"""
import argparse
import json
import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
MMDET_PY = "/home/adas/miniconda3/envs/open-mmlab/bin/python"
YOLO_PY = "/home/adas/miniconda3/envs/yolodet-gpu/bin/python"
BASELINES = [("P-stock", "out/cp_pillar_s10.jsonl"), ("P-tuned", "out/cp_pillar_tuned_s10.jsonl"),
             ("V-tuned", "out/cp_voxel_tuned_s10.jsonl"), ("LION", "out/lion_s10.jsonl")]


def run(cmd, env=None, log=None):
    print("+", " ".join(cmd), flush=True)
    e = dict(os.environ, **(env or {}))
    r = subprocess.run(cmd, cwd=HERE, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if log:
        open(log, "w").write(r.stdout)
    if r.returncode:
        print(r.stdout[-3000:])
        raise SystemExit(f"failed: {cmd[:3]}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folds", nargs="+")
    ap.add_argument("--out", default=os.path.join(HERE, "out", "ft", "cv"))
    ap.add_argument("--variant", nargs="+", default=["P-finetuned="],
                    help="name=suffix: model <fold><suffix>/model.pth; suffix _wiseNN builds a weight blend "
                         "(wise_ft.py, alpha 0.NN) of <fold>/model.pth if missing")
    ap.add_argument("--device", default="cuda:0", help="cpu while the GPU is busy training (~1.4 s per scan)")
    ap.add_argument("--yolo-cfg", default=os.environ.get("YOLO_CONFIG_DIR", "/tmp/yolo_cfg_cv_eval"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    variants = []
    for v in a.variant:
        name, suffix = v.split("=")
        recs = {}
        for fold in a.folds:
            fd = fold.rstrip("/") + suffix
            sp = json.load(open(os.path.join(fold, "split.json")))
            if not os.path.exists(os.path.join(fd, "model.pth")) and "_wise" in suffix:
                alpha = "0." + suffix.split("_wise")[1].lstrip("0")
                run([MMDET_PY, "wise_ft.py", os.path.join(fold, "model.pth"), alpha, os.path.join(fd, "model.pth")])
            hp = os.path.join(fd, "heldout.jsonl")
            if not os.path.exists(hp):
                run([MMDET_PY, "-W", "ignore", "run_centerpoint.py", "--model", "pillar", "--ckpt", os.path.join(fd, "model.pth"),
                     "--range", "76.8", "--max-voxels", "200000", "--ground-normalize", "--device", a.device,
                     "--frames", ",".join(map(str, sp["test"])), "--out", hp], log=os.path.join(fd, "heldout.log"),
                    env={"OMP_NUM_THREADS": "8"})
            for r in map(json.loads, open(hp)):
                assert r["frame"] not in recs, f"scan {r['frame']} held out by two folds"
                recs[r["frame"]] = r
        frames = sorted(recs)
        merged = os.path.join(a.out, f"{name}_heldout.jsonl")
        with open(merged, "w") as f:
            for k in frames:
                f.write(json.dumps(recs[k]) + "\n")
        variants.append((name, merged))
    names, paths = [], []
    for nm, p in BASELINES:
        sub = os.path.join(a.out, f"{nm}.jsonl")
        with open(sub, "w") as f:
            for r in map(json.loads, open(os.path.join(HERE, p))):
                if r["frame"] in recs:
                    f.write(json.dumps(r) + "\n")
        names.append(nm)
        paths.append(sub)
    names[2:2] = [n for n, _ in variants]
    paths[2:2] = [p for _, p in variants]
    print(f"{len(frames)} held-out scans from {len(a.folds)} folds")

    no_lion = [(n, p) for n, p in zip(names, paths) if n != "LION"]
    out = run(["python3", "intersection_eval.py", *[p for _, p in no_lion], "--names", *[n for n, _ in no_lion],
               "--out", os.path.join(a.out, "intersections.json")])
    open(os.path.join(a.out, "intersections.txt"), "w").write(out)
    print(out)
    os.makedirs(a.yolo_cfg, exist_ok=True)
    out = run([YOLO_PY, "cam_ref.py", "eval", *paths, "--names", *names], env={"YOLO_CONFIG_DIR": a.yolo_cfg})
    shutil.copy(os.path.join(HERE, "out", "cam_ref", "cam_eval.json"), os.path.join(a.out, "cam_eval.json"))
    open(os.path.join(a.out, "cam_eval.txt"), "w").write(out)
    print(out)
    out = run(["python3", "compare.py", *paths, "--names", *names])
    open(os.path.join(a.out, "compare.txt"), "w").write(out)
    print(out)


if __name__ == "__main__":
    main()
