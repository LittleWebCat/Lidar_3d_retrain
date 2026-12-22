"""Offboard pseudo-labels for fine-tuning a detector on this recording.

    python3 pseudo_labels.py --lion out/lion_s10.jsonl --aux out/cp_voxel_tuned_s10.jsonl \
        --out out/pseudo/labels.jsonl [--viz 2264,3122]

Teachers: LION (most precise, but its grid ends at +-54 m) and the tuned voxel CenterPoint
(range 75.6 m + ground-normalised input; sees far vehicles but has more false positives).
Per scan, their boxes are fused (same object group, centres within a gate). Fused boxes are linked
into tracks in the world frame over the whole drive (offline, so a far car's track also knows what
LION saw when the car was close). A track becomes a training object if:
  * it spends >= 4 scans where LION can see it (|x|,|y| < 50 m): LION must have detected it in
    >= 25% of those scans (score >= 0.3, peak >= 0.4) - rejects the voxel model's static false
    positives (walls read as trailers, ...) as soon as the ego car comes close enough for LION;
  * otherwise (never within LION's reach): only vehicles the voxel model calls car/truck, seen in
    >= 8 scans with a peak score >= 0.5.
Track objects get one size (median), smoothed heading (one heading for parked objects; the motion
direction for moving ones), LION's velocity where available (else the track's), and are
interpolated through gaps of up to 1 s. Every other box with score >= --ignore-score is written as
an "ignore" box: training puts no loss around it (neither object nor background).

Output (one line per scan, calibration frame, sensor z, same box dicts as the detectors):
    {"frame": k, "boxes": [...], "ignore": [...]}
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.environ.get("REC_DIR", os.path.join(os.path.dirname(HERE), "20261125_125612"))
GROUPS = {"car": "veh", "truck": "veh", "bus": "veh", "trailer": "veh", "construction_vehicle": "veh",
          "pedestrian": "ped", "bicycle": "cyc", "motorcycle": "cyc", "barrier": "barrier", "traffic_cone": "cone"}
GATE = dict(veh=2.0, ped=1.0, cyc=1.5, barrier=1.0, cone=0.7)      # fusion / tracking gate (m)
GATE_GROW = dict(veh=0.3, ped=0.15, cyc=0.3, barrier=0.05, cone=0.05)  # extra gate per missed record
NMIN = dict(veh=6, ped=5, cyc=5, barrier=4, cone=4)                 # min detections in a track
PEAK = dict(veh=0.5, ped=0.45, cyc=0.4, barrier=0.4, cone=0.4)      # min peak score of a track
DEDUP = dict(veh=1.5, ped=0.5, cyc=0.8, barrier=0.5, cone=0.4)  # same-scan duplicate tracks (m)
COV = 50.0      # LION is trusted where |x| and |y| < COV (its BEV grid ends at 54 m)
MAX_GAP = 10    # records (1 s at the 10 Hz record rate)
DT = 0.1        # s between records (every 2nd scan of a 20 Hz LiDAR)


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def load(path):
    return sorted((json.loads(l) for l in open(path)), key=lambda r: r["frame"])


def yaw_of(T):
    return float(np.arctan2(T[1, 0], T[0, 0]))


def fuse(rl, rv, min_score):
    """One scan: LION boxes + aux boxes -> fused detections (geometry from LION when both exist)."""
    L = [x for x in rl["dets"] if x["score"] >= min_score]
    V = [dict(x) for x in rv["dets"] if x["score"] >= min_score]
    for x in V:  # run_centerpoint's corner-derived yaw points backwards unless set from motion (|v| > 1)
        if np.hypot(*x["vel"]) <= 1.0:
            x["yaw"] = float(wrap(x["yaw"] + np.pi))
    pairs = []
    for i, a in enumerate(L):
        for j, b in enumerate(V):
            g = GROUPS[a["label"]]
            if g != GROUPS[b["label"]]:
                continue
            d = np.hypot(a["center"][0] - b["center"][0], a["center"][1] - b["center"][1])
            if d < GATE[g]:
                pairs.append((d, i, j))
    mi, mj = {}, {}
    for _, i, j in sorted(pairs):
        if i not in mi and j not in mj:
            mi[i], mj[j] = j, i
    out = []
    for i, a in enumerate(L):
        out.append(dict(a, group=GROUPS[a["label"]], sL=a["score"], sV=V[mi[i]]["score"] if i in mi else 0.0,
                        vlabel=V[mi[i]]["label"] if i in mi else None))
    for j, b in enumerate(V):
        if j not in mj:
            out.append(dict(b, group=GROUPS[b["label"]], sL=0.0, sV=b["score"], vlabel=b["label"]))
    for d in out:
        d["s"] = max(d["sL"], d["sV"])
    return out


def center_in(a, b):
    """BEV centre of box a inside box b."""
    d = np.array(a["center"][:2]) - np.array(b["center"][:2])
    c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
    return abs(d[0] * c + d[1] * s) < b["size"][0] / 2 and abs(-d[0] * s + d[1] * c) < b["size"][1] / 2


def duplicate(a, b):
    """Same object group and centres close, or one centre inside the other box (long trucks: two
    tracks on the front / back half have centres several metres apart)."""
    g = GROUPS[a["label"]]
    if GROUPS[b["label"]] != g:
        return False
    return (np.hypot(a["center"][0] - b["center"][0], a["center"][1] - b["center"][1]) < DEDUP[g]
            or center_in(a, b) or center_in(b, a))


def link(fused, frames, P):
    """Greedy constant-velocity tracker per object group in the world frame."""
    tracks = []
    for g in GATE:
        active = []
        for ri, (k, dets) in enumerate(zip(frames, fused)):
            D = [d for d in dets if d["group"] == g]
            W = [P[k][:2, :2] @ np.array(d["center"][:2]) + P[k][:2, 3] for d in D]
            cand = []
            for ti, t in enumerate(active):
                gap = ri - t["last"]
                pred = t["xy"] + t["v"] * DT * gap
                for j, w in enumerate(W):
                    dist = float(np.linalg.norm(w - pred))
                    if dist < GATE[g] + GATE_GROW[g] * gap:
                        cand.append((dist - 0.5 * D[j]["s"], ti, j))
            ut, ud = set(), set()
            for _, ti, j in sorted(cand):
                if ti in ut or j in ud:
                    continue
                ut.add(ti), ud.add(j)
                t = active[ti]
                gap = ri - t["last"]
                t["v"] = 0.7 * t["v"] + 0.3 * (W[j] - t["xy"]) / (DT * gap)
                t["xy"], t["last"] = W[j], ri
                t["recs"].append((ri, D[j]))
            for j, d in enumerate(D):
                if j not in ud and d["s"] >= 0.2:
                    v = P[k][:2, :2] @ np.array(d["vel"], float)
                    t = dict(group=g, xy=W[j], v=v, last=ri, recs=[(ri, d)])
                    tracks.append(t)
                    active.append(t)
            active = [t for t in active if ri - t["last"] <= MAX_GAP]
    return tracks


def confirm(t, frames):
    g, recs = t["group"], t["recs"]
    dets = [d for _, d in recs]
    sL = np.array([d["sL"] for d in dets])
    sV = np.array([d["sV"] for d in dets])
    in_cov = np.array([abs(d["center"][0]) < COV and abs(d["center"][1]) < COV for d in dets])
    n, l_vis, l_hits = len(dets), int(in_cov.sum()), int((sL >= 0.3).sum())
    peak = max(sL.max(), sV.max())
    if l_vis >= 4:
        ok = (l_hits >= max(2, 0.25 * l_vis) and sL.max() >= 0.4 and n >= NMIN[g] and peak >= PEAK[g])
        why = "lion"
    else:
        vl = Counter(d["vlabel"] for d in dets if d["vlabel"]).most_common(1)
        ok = g == "veh" and n >= 8 and sV.max() >= 0.5 and bool(vl) and vl[0][0] in ("car", "truck")
        why = "far"
    t.update(n=n, l_vis=l_vis, l_hits=l_hits, peak=float(peak), ok=bool(ok), why=why)
    return ok


def finalize(t, frames, P):
    """Per-record boxes of a confirmed track (calibration frame of each record's scan)."""
    recs = t["recs"]
    dets = [d for _, d in recs]
    ri = np.array([r for r, _ in recs])
    lion = [d for d in dets if d["sL"] > 0]
    src = lion if lion else dets
    votes = Counter()
    for d in src:
        votes[d["label"]] += d["s"]
    label = votes.most_common(1)[0][0]
    sz = np.array([d["size"] for d in src])
    w = np.array([d["s"] for d in src])
    top = w >= np.quantile(w, 0.5)
    size = np.median(sz[top], 0)
    # world-frame centres and headings
    w3 = np.array([P[frames[r]][:3, :3] @ np.array(d["center"]) + P[frames[r]][:3, 3] for r, d in recs])
    hw = np.array([wrap(d["yaw"] + yaw_of(P[frames[r]])) for r, d in recs])
    full = np.arange(ri[0], ri[-1] + 1)
    xyz = np.stack([np.interp(full, ri, w3[:, i]) for i in range(3)], 1)
    # velocity from a local line fit (+-4 records) of the world positions
    vw = np.zeros((len(full), 2))
    for i, r in enumerate(full):
        s = (ri >= r - 4) & (ri <= r + 4)
        if s.sum() >= 3:
            tt = ri[s] * DT
            for c in range(2):
                vw[i, c] = np.polyfit(tt, w3[s, c], 1)[0]
    speed = np.linalg.norm(vw, axis=1)
    disp = np.linalg.norm(w3[-1, :2] - w3[0, :2])
    moving = np.quantile(speed, 0.8) > 1.0 and disp > 3.0
    if not moving:
        # parked / waiting: one heading for the whole track (axis from all boxes, sign by vote)
        ax = 0.5 * np.arctan2(np.sum(np.sin(2 * hw)), np.sum(np.cos(2 * hw)))
        hl = np.array([wrap(d["yaw"] + yaw_of(P[frames[r]])) for r, d in recs if d["sL"] > 0]) if lion else hw
        if np.sum(np.cos(hl - ax)) < 0:
            ax += np.pi
        head = np.full(len(full), ax)
        vw[:] = 0
    else:
        c2 = np.interp(full, ri, np.cos(hw))
        s2 = np.interp(full, ri, np.sin(hw))
        head = np.arctan2(s2, c2)
        mv = speed > 1.0
        flip = mv & (np.cos(head - np.arctan2(vw[:, 1], vw[:, 0])) < 0)
        head[flip] += np.pi
    by_r = {r: d for r, d in recs}
    out = {}
    for i, r in enumerate(full):
        T = P[frames[r]]
        R = T[:3, :3]
        c = R.T @ (xyz[i] - T[:3, 3])
        d = by_r.get(r)
        if d is not None and d["sL"] > 0 and moving:
            v = np.array(d["vel"], float)   # LION's own (absolute) velocity, sensor axes
        else:
            v = R[:2, :2].T @ vw[i]
        out[r] = dict(label=label, score=1.0, center=np.round(c, 3).tolist(), size=np.round(size, 3).tolist(),
                      yaw=round(float(wrap(head[i] - yaw_of(T))), 4), vel=np.round(v, 3).tolist(),
                      interp=d is None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lion", default=os.path.join(HERE, "out", "lion_s10.jsonl"))
    ap.add_argument("--aux", default=os.path.join(HERE, "out", "cp_voxel_tuned_s10.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "out", "pseudo", "labels.jsonl"))
    ap.add_argument("--min-score", type=float, default=0.1)
    ap.add_argument("--ignore-score", type=float, default=0.2)
    ap.add_argument("--viz", default=None, help="comma list of scans: BEV picture of the labels")
    a = ap.parse_args()
    P = np.load(os.path.join(REC, "hdmap_labeling", "output", "poses.npz"))["poses"]
    rl, rv = load(a.lion), load(a.aux)
    common = sorted({r["frame"] for r in rl} & {r["frame"] for r in rv})
    rl = [r for r in rl if r["frame"] in set(common)]
    rv = [r for r in rv if r["frame"] in set(common)]
    frames = [r["frame"] for r in rl]
    fused = [fuse(x, y, a.min_score) for x, y in zip(rl, rv)]
    tracks = link(fused, frames, P)
    per = defaultdict(list)
    tid_of = {}
    for tid, t in enumerate(tracks):
        for _, d in t["recs"]:
            tid_of[id(d)] = tid
        if confirm(t, frames):
            for r, b in finalize(t, frames, P).items():
                per[r].append(dict(b, track=tid))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    stats = Counter()
    with open(a.out, "w") as f:
        for ri, k in enumerate(frames):
            # two confirmed tracks on one object (LION car + voxel truck split, front / back of a long truck):
            # keep the better track, the other becomes an ignore box
            boxes, ign = [], []
            q = lambda b: (tracks[b["track"]]["l_hits"], tracks[b["track"]]["n"], tracks[b["track"]]["peak"])
            for b in sorted(per.get(ri, []), key=q, reverse=True):
                if any(duplicate(b, o) for o in boxes):
                    ign.append(dict(label=b["label"], score=0.5, center=b["center"], size=b["size"], yaw=b["yaw"]))
                    stats["dup"] += 1
                else:
                    boxes.append(b)
            for d in fused[ri]:
                t = tracks[tid_of[id(d)]] if id(d) in tid_of else None
                if (t is None or not t["ok"]) and d["s"] >= a.ignore_score:
                    ign.append(dict(label=d["label"], score=round(d["s"], 3), center=d["center"], size=d["size"],
                                    yaw=d["yaw"]))
            for b in boxes:
                r = np.hypot(*b["center"][:2])
                stats[(b["label"], "0-50m" if r < 50 else "50m+")] += 1
                stats["interp"] += b["interp"]
            stats["ignore"] += len(ign)
            f.write(json.dumps(dict(frame=k, boxes=boxes, ignore=ign)) + "\n")
    ok = [t for t in tracks if t["ok"]]
    print(f"{len(frames)} scans, {len(tracks)} tracks, {len(ok)} confirmed "
          f"({sum(t['why'] == 'far' for t in ok)} far-only vehicle tracks)")
    rej = Counter((t["group"], t["why"]) for t in tracks if not t["ok"] and t["peak"] >= 0.5)
    print("rejected tracks with a peak score >= 0.5:", dict(rej))
    print(f"label boxes per scan: {sum(v for k, v in stats.items() if isinstance(k, tuple)) / len(frames):.1f} "
          f"(interpolated {stats['interp']}, duplicates dropped {stats['dup']}), ignore boxes per scan: {stats['ignore'] / len(frames):.1f}")
    for lab in GROUPS:
        print(f"  {lab:22s} 0-50m {stats[(lab, '0-50m')]:6d}   50m+ {stats[(lab, '50m+')]:6d}")
    print("wrote", a.out)
    if a.viz:
        import cv2

        import render
        from render import box_corners, render_bev, to_px
        render.BX, render.BY, render.PPM = (-80.0, 80.0), (-80.0, 80.0), 5
        meta = json.load(open(os.path.join(HERE, "out", "lion_s10_meta.json")))
        by = {json.loads(l)["frame"]: json.loads(l) for l in open(a.out)}
        for k in map(int, a.viz.split(",")):
            img = render_bev(k, by[k]["boxes"], 0.0, meta["ground_z"])
            for b in by[k]["ignore"]:
                c = to_px(box_corners(dict(b, score=1.0))[:4, :2]).astype(np.int32)
                cv2.polylines(img, [c], True, (110, 110, 110), 1)
            p = os.path.join(os.path.dirname(os.path.abspath(a.out)), f"labels_{k:06d}.jpg")
            cv2.imwrite(p, img)
            print("wrote", p)


if __name__ == "__main__":
    main()
