"""Vehicle detection at the mapped intersections, split by lane relative to the ego car.

    python3 intersection_eval.py --ref out/lion_s10.jsonl \
        out/cp_pillar_s10.jsonl out/cp_voxel_s10.jsonl --names CP-Pillars CP-Voxel

Uses the HD map of this drive (REC/hdmap_labeling/output/hdmap_refined.json): every intersection's
polygon and legs. While the ego car is within --radius of an intersection, every vehicle is put in
a zone:
    inside            inside the intersection polygon
    <leg>/<dir>       on a leg's travel lanes; leg = entry (the leg ego arrives from), far (straight
                      across = the opposite approach), left, right (cross street); dir = in (driving
                      towards the junction) or out (driving away)
    <leg>/curb        beside the travel lanes (parked cars)
Reference objects = tracks built from the --ref run (default: LION) - vehicle boxes linked over time
in the world frame, kept if seen >= 8 times with a peak score >= 0.5, short gaps (<= 1 s) filled.
A model "finds" a reference object if it has a vehicle box (car/truck/bus/trailer/construction
vehicle, class confusion not penalised) with score >= --thr whose centre is within 2 m.
Extra boxes: model vehicle boxes >= --thr in a zone that match no reference object and no --ref box
(score >= 0.1) - likely false positives (or objects the reference also missed).
"""
import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np
from matplotlib.path import Path as MplPath

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.environ.get("REC_DIR", os.path.join(os.path.dirname(HERE), "20261125_125612"))
VEH = {"car", "truck", "bus", "trailer", "construction_vehicle"}
RANGES = [(0, 20), (20, 35), (35, 50), (50, 1e9)]
RNAMES = ["0-20m", "20-35m", "35-50m", "50m+"]


def load_poses():
    d = np.load(os.path.join(REC, "hdmap_labeling", "output", "poses.npz"))
    return d["poses"]


def to_world(P, k, c):
    return P[k][:2, :2] @ np.asarray(c[:2], float) + P[k][:2, 3]


class Intersection:
    def __init__(self, it, lanes, P, radius):
        self.id = it["id"]
        poly = np.array(it["polygon"])[:, :2]
        self.path = MplPath(poly)
        self.c = poly.mean(0)
        self.kind = {4: "4-way", 3: "T"}.get(len(it["legs"]), f"{len(it['legs'])}-leg")
        self.legs = []
        for lg in it["legs"]:
            th = np.deg2rad(float(re.search(r"\(([-\d.]+) deg\)", lg["name"]).group(1)))
            a = np.array([np.cos(th), np.sin(th)])
            lat = {}
            for k in ("inbound", "outbound"):
                vals = []
                for i in lg[k]:
                    cl = np.array(lanes[i]["centerline"])[:, :2] - self.c
                    al, la = cl @ a, a[0] * cl[:, 1] - a[1] * cl[:, 0]
                    s = (al > 5) & (al < 40)
                    if s.any():
                        vals.append(float(np.median(la[s])))
                lat[k] = vals
            if lat["inbound"] and lat["outbound"]:
                split = (min(lat["inbound"]) + max(lat["outbound"])) / 2
                lo, hi = min(lat["outbound"]) - 1.9, max(lat["inbound"]) + 1.9
            elif lat["inbound"]:
                split = min(lat["inbound"]) - 1.75
                lo, hi = split - 3.6, max(lat["inbound"]) + 1.9
            elif lat["outbound"]:
                split = max(lat["outbound"]) + 1.75
                lo, hi = min(lat["outbound"]) - 1.9, split + 3.6
            else:
                split, lo, hi = 0.0, -3.6, 3.6
            self.legs.append(dict(theta=th, a=a, split=split, lo=lo, hi=hi))
        # the pass: frames with ego within `radius` of the centre; entry leg = where ego comes from
        ego = P[:, :2, 3]
        near = np.where(np.linalg.norm(ego - self.c, axis=1) < radius)[0]
        self.frames = set(near.tolist())
        v0 = ego[near[0]] - self.c
        ang0 = np.arctan2(v0[1], v0[0])
        entry = int(np.argmin([abs(np.angle(np.exp(1j * (L["theta"] - ang0)))) for L in self.legs]))
        h = self.legs[entry]["theta"] + np.pi  # ego heading when arriving
        for i, L in enumerate(self.legs):
            rel = np.degrees(np.angle(np.exp(1j * (L["theta"] - h))))
            L["rel"] = "entry" if i == entry else ("far" if abs(rel) < 45 else "left" if rel > 0 else
                                                     "right" if rel < 0 and abs(rel) < 135 else "entry2")

    def zone(self, p):
        if self.path.contains_point(p):
            return "inside"
        v = p - self.c
        ang = np.arctan2(v[1], v[0])
        i = int(np.argmin([abs(np.angle(np.exp(1j * (L["theta"] - ang)))) for L in self.legs]))
        L = self.legs[i]
        along, lat = v @ L["a"], L["a"][0] * v[1] - L["a"][1] * v[0]
        if along < 0 or along > 80 or lat < L["lo"] - 4 or lat > L["hi"] + 4:
            return None
        if lat < L["lo"] or lat > L["hi"]:
            return f"{L['rel']}/curb"
        return f"{L['rel']}/{'in' if lat > L['split'] else 'out'}"


def track_reference(recs, P, min_hits=8, peak=0.5, gate=2.0, max_gap=10):
    """Greedy world-frame tracker over vehicle boxes; returns {record index: [(tid, xy, label)]}."""
    tracks, active = [], []
    for ri, r in enumerate(recs):
        dets = sorted([x for x in r["dets"] if x["label"] in VEH and x["score"] >= 0.15],
                      key=lambda x: -x["score"])
        dt = 0.1
        used = set()
        for t in active:
            gap = ri - t["last"]
            pred = t["xy"][-1] + t["v"] * dt * gap
            best, bd = None, gate + 0.3 * gap
            for j, x in enumerate(dets):
                if j in used:
                    continue
                d = np.linalg.norm(to_world(P, r["frame"], x["center"]) - pred)
                if d < bd:
                    best, bd = j, d
            if best is not None:
                used.add(best)
                x = dets[best]
                w = to_world(P, r["frame"], x["center"])
                t["v"] = 0.7 * t["v"] + 0.3 * (w - t["xy"][-1]) / (dt * gap)
                t["ri"].append(ri), t["xy"].append(w), t["sc"].append(x["score"]), t["lab"].append(x["label"])
                t["last"] = ri
        for j, x in enumerate(dets):
            if j not in used and x["score"] >= 0.3:
                w = to_world(P, r["frame"], x["center"])
                v = P[r["frame"]][:2, :2] @ np.array(x["vel"])
                t = dict(ri=[ri], xy=[w], sc=[x["score"]], lab=[x["label"]], v=v, last=ri)
                tracks.append(t)
                active.append(t)
        active = [t for t in active if ri - t["last"] <= max_gap]
    ref = defaultdict(list)
    for tid, t in enumerate(tracks):
        if len(t["ri"]) < min_hits or max(t["sc"]) < peak:
            continue
        lab = max(set(t["lab"]), key=t["lab"].count)
        ri = np.array(t["ri"])
        xy = np.array(t["xy"])
        for k in range(ri[0], ri[-1] + 1):
            j = np.searchsorted(ri, k)
            if ri[j] == k:
                p = xy[j]
            else:  # interpolate inside a gap
                f = (k - ri[j - 1]) / (ri[j] - ri[j - 1])
                p = (1 - f) * xy[j - 1] + f * xy[j]
            ref[k].append((tid, p, lab))
    return ref


def evaluate(recs, ref_recs, ref, P, inters, thr):
    found = defaultdict(lambda: [0, 0])  # (kind, zone, range) -> [found, total]
    extra = defaultdict(int)
    misses = []
    for ri, (r, rr) in enumerate(zip(recs, ref_recs)):
        k = r["frame"]
        its = [I for I in inters if k in I.frames]
        if not its:
            continue
        I = min(its, key=lambda I: np.linalg.norm(P[k][:2, 3] - I.c))
        ego = P[k][:2, 3]
        mb = [(to_world(P, k, x["center"]), x) for x in r["dets"] if x["label"] in VEH and x["score"] >= thr]
        mxy = np.array([w for w, _ in mb]).reshape(-1, 2)
        allm = [(to_world(P, k, x["center"]), x) for x in r["dets"] if x["label"] in VEH]
        used = np.zeros(len(mb), bool)
        for tid, p, lab in ref.get(ri, []):
            z = I.zone(p)
            if z is None:
                continue
            rng = np.linalg.norm(p - ego)
            rb = RNAMES[[i for i, (a, b) in enumerate(RANGES) if a <= rng < b][0]]
            d = np.linalg.norm(mxy - p, axis=1) if len(mb) else np.array([])
            ok = bool(len(d) > 0 and d.min() < 2.0)
            if ok:
                used[int(np.argmin(d))] = True
            for key in ((I.kind, z, rb), (I.kind, z, "all"), ("any", z.split("/")[-1] if z != "inside" else z, rb)):
                found[key][0] += ok
                found[key][1] += 1
            if not ok:
                near = [(float(np.linalg.norm(w - p)), x) for w, x in allm]
                near = min(near, key=lambda t: t[0]) if near else (None, None)
                misses.append(dict(frame=k, record=ri, inter=I.id, kind=I.kind, zone=z, range=round(float(rng), 1),
                                   track=tid, label=lab, xy=np.round(p, 2).tolist(),
                                   nearest_any_score=(dict(dist=round(near[0], 2), score=near[1]["score"],
                                                           label=near[1]["label"]) if near[1] else None)))
        rxy = np.array([to_world(P, k, x["center"]) for x in rr["dets"] if x["label"] in VEH and x["score"] >= 0.1]
                       ).reshape(-1, 2)
        refxy = np.array([p for _, p, _ in ref.get(ri, [])]).reshape(-1, 2)
        for j, (w, x) in enumerate(mb):
            if used[j]:
                continue
            z = I.zone(w)
            if z is None:
                continue
            near_ref = len(refxy) and np.linalg.norm(refxy - w, axis=1).min() < 2.0
            near_raw = len(rxy) and np.linalg.norm(rxy - w, axis=1).min() < 2.0
            if not near_ref and not near_raw:
                extra[(I.kind, z)] += 1
                extra[("any", z.split("/")[-1] if z != "inside" else z)] += 1
    return found, extra, misses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--ref", default=os.path.join(HERE, "out", "lion_s10.jsonl"))
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--radius", type=float, default=60.0, help="ego distance to an intersection centre")
    ap.add_argument("--out", default=None, help="json with all numbers (default: next to the first run)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    names = a.names or [os.path.basename(p) for p in a.runs]
    P = load_poses()
    m = json.load(open(os.path.join(REC, "hdmap_labeling", "output", "hdmap_refined.json")))
    lanes = {l["id"]: l for l in m["lanes"]}
    inters = [Intersection(it, lanes, P, a.radius) for it in m["intersections"] if len(it["legs"]) >= 3]
    ref_recs = [json.loads(l) for l in open(a.ref)]
    ref = track_reference(ref_recs, P)  # tracks use every reference frame
    runs = [{r["frame"]: r for r in map(json.loads, open(p))} for p in a.runs]
    # score only frames every run has (experiment runs may cover just the intersection passes)
    keep = [ri for ri, r in enumerate(ref_recs) if all(r["frame"] in rr for rr in runs)]
    sub_ref = {i: ref.get(ri, []) for i, ri in enumerate(keep)}
    res = {}
    for name, rr in zip(names, runs):
        recs = [rr[ref_recs[ri]["frame"]] for ri in keep]
        f, e, miss = evaluate(recs, [ref_recs[ri] for ri in keep], sub_ref, P, inters, a.thr)
        res[name] = dict(found={"|".join(k): v for k, v in f.items()}, extra={"|".join(k): v for k, v in e.items()},
                         misses=miss)
    out = a.out or os.path.splitext(a.runs[0])[0] + "_intersections.json"
    json.dump(dict(ref=a.ref, thr=a.thr, intersections={I.id: dict(kind=I.kind, legs=[L["rel"] for L in I.legs])
                                                        for I in inters}, results=res), open(out, "w"), indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    if a.quiet:
        return
    print(f"reference: tracks from {os.path.basename(a.ref)}; model boxes >= {a.thr}; "
          f"cells = share of reference vehicles found (n = reference vehicle-frames)\n")
    zones = ["far/in", "far/out", "left/in", "left/out", "right/in", "right/out", "entry/out", "inside"]
    for kind in ("4-way", "T"):
        print(f"--- {kind} intersections ---")
        print(f"{'zone':12s}{'n':>7s}" + "".join(f"{n:>14s}" for n in names) + "   extra boxes")
        for z in zones:
            n = res[names[0]]["found"].get(f"{kind}|{z}|all", [0, 0])[1]
            if not n:
                continue
            cells = "".join(f"{res[nm]['found'][f'{kind}|{z}|all'][0] / n:>14.1%}" for nm in names)
            ex = " / ".join(str(res[nm]["extra"].get(f"{kind}|{z}", 0)) for nm in names)
            print(f"{z:12s}{n:7d}{cells}   {ex}")
    print("\n--- all intersections, travel lanes by range ---")
    for z in ("in", "out", "inside"):
        for rb in RNAMES:
            n = res[names[0]]["found"].get(f"any|{z}|{rb}", [0, 0])[1]
            if not n:
                continue
            cells = "".join(f"{res[nm]['found'][f'any|{z}|{rb}'][0] / n:>14.1%}" for nm in names)
            print(f"{z + ' ' + rb:18s}{n:7d}{cells}")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
