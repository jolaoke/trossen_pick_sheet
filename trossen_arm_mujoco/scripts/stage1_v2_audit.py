"""Audit of the Stage 1 v2 success checks (scooped, clamped, lifted) on the 400-episode test set.

The env's checks read contact-force directions. When a finger sinks past the sheet's mid-plane
(collision radius 1 mm) MuJoCo resolves the contact from the far side and the normal flips, so a
fingertip pressing on top of the sheet can count as "under" it; and the clamp and scoop checks have
hard thresholds (along >= 0.5, tip force > 5 mN) that real grasps can miss. This script replays every
test episode (asserting the stored checks reproduce) and labels each check a second way, from
geometry rather than contact normals:

- side of a finger: sign of (finger geom centre - touched triangle centroid) . triangle normal,
  with the normal oriented to the sheet's top face at rest, so "below" stays the underside as the
  sheet bends;
- scooped_geo: the fingertip touches the sheet's underside, without a contact deeper than the
  through-depth, for at least T seconds of the close, and the tip has not passed through the sheet
  (crossings, below). via_through (an underside contact that began within 0.2 s of a deep tip
  contact) is reported only: it was meant to catch a tip pushed through the sheet, but on review of
  8 of its episodes (C0-C3) every one was the sheet's edge riding up over the tip's wedge, the deep
  contact being the tip pressing on the edge. It was dropped from the scoop check on 5 Dec after
  the run, on that review; the crossing detector covers pass-throughs in the sheet's interior;
- clamped_geo: in the hold, the left finger and the right finger (tip + proximal) touch opposite
  sides of the sheet for at least a fraction F of the hold;
- lifted_geo: in the hold, every sheet vertex is above the table by at least Z, there is no
  sheet-table contact, the sheet keeps its distance to the gripper, and the fingers carry most of the
  gripper-sheet contact force (not the housing);
- skewered: a finger deeper than the through-depth for over half of the hold;
- crossings: a fingertip (the anchor finger's tip box, or the compliant distal tip) whose centre passes
  from one side of the sheet to the other in the sheet's interior (over 3 mm from its edge in the rest
  shape). Contact depth can stay under 0.5 mm while this happens (C4, seed 5300019: the anchor tip goes
  through during the close), so it is tracked from geometry: the centre's signed height above the
  nearest triangle changes sign between two physics steps, within 2 mm of the sheet on both, over the
  same patch. Getting under the sheet around its edge is not a crossing. Each crossing records how far
  the centre then goes on the new side (until it crosses back). A crossing away from the fingertip's
  home side (where it first met the sheet) that goes beyond THROUGH_M is a pass-through and fails the
  episode; a shallower one is "embedded" (the fingertip sank into the sheet's collision layer and came
  back: reported, does not fail). Crossings back to the home side are returns.

Pass-through scoring (decided 5 Dec, before the audit ran): the headline counts a grasp in which the
anchor fingertip passed through the sheet as a success when the rest of it succeeds, since with real
paper the anchor would have stayed on top and pressed the sheet into the same grasp. The anchor's own
side is then not required for the clamp (it may end up threaded), only the right finger's. The strict
count, where any pass-through fails, is reported alongside, and the report says whether the two give
different conclusions. A distal tip pushed through the sheet is never a scoop, under either count.

Each label is computed at three thresholds; the contact checks are also recomputed with looser
thresholds. Violations (penetration of finger into table, sheet into table, finger into sheet;
housing contact) are logged per episode.

    .venv/bin/python trossen_arm_mujoco/scripts/stage1_v2_audit.py run [--workers 24] [--seeds ...]
    .venv/bin/python trossen_arm_mujoco/scripts/stage1_v2_audit.py report
    .venv/bin/python trossen_arm_mujoco/scripts/stage1_v2_audit.py clips [--n 8]   # blind clips for labelling
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import random
import subprocess
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from trossen_arm_mujoco.scripts import stage1_v2  # noqa: F401  (v2 settings, effort force signal)
from trossen_arm_mujoco.scripts import stage1 as s1
from trossen_arm_mujoco.scoop_env import ScoopEnv
from trossen_arm_mujoco.src.scoop_controllers import make_controller

OUT = s1.OUT / "audit"
CLOSE, HOLD = 2, 4
DEEP_M = (1.25e-3, 1.5e-3, 2.0e-3)  # finger deeper than this into the sheet = through its mid-plane
SCOOP_S = (0.02, 0.05, 0.1)
CLAMP_FRAC = (0.5, 0.8, 0.95)
LIFT_Z = (0.002, 0.005, 0.02)
GAP_DRIFT_M = 0.01  # sheet-to-gripper distance may change by at most this over the hold
MIN_F = 1e-3  # N, contact force counted at all
CROSS_NEAR_M = 0.002  # a sign change of the centre's height counts within this distance of the sheet
EDGE_M = 0.003  # crossings closer than this to the sheet's edge (rest shape) are going around it
THROUGH_M = (0.0005, 0.001, 0.002)  # a crossing whose centre goes this far on the new side is a pass-through
ENV = None


class Auditor:
    """Per-substep geometric bookkeeping, attached to a ScoopEnv (works for any policy driving it)."""

    def __init__(self, env: ScoopEnv):
        self.env, m = env, env.model
        sim = env.sim
        self.left, self.right, self.tip, self.housing = sim.left, sim.right, sim.distal, sim.other - sim.left - sim.right
        self.table = sim.table
        self.elem = m.flex_elem[: 3 * m.flex_elemnum[0]].reshape(-1, 3)
        self.radius = float(m.flex_radius[0])
        self.f6 = np.zeros(6)
        # fingertips small enough for their centre to stand for them: the anchor tip box, the distal tip parts
        self.track = {g: ("anchor" if g in self.left else "tip") for g in sorted(self.left | self.tip)
                      if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_rbound[g] <= 0.016}
        self.nbr = [{j for j in range(len(self.elem)) if set(self.elem[j]) & set(self.elem[k])} for k in range(len(self.elem))]
        orig = env._substep_metrics

        def hooked():
            orig()
            self.substep()

        env._substep_metrics = hooked

    def reset(self):
        d, m = self.env.data, self.env.model
        self.table_z = float(d.geom_xpos[self.table][2] + m.geom_size[self.table][2])
        V = d.flexvert_xpos
        n = np.cross(V[self.elem[:, 1]] - V[self.elem[:, 0]], V[self.elem[:, 2]] - V[self.elem[:, 0]])
        self.flip = -1.0 if np.mean(n[:, 2]) < 0 else 1.0  # orient normals to the top face at rest
        self.dt = m.opt.timestep
        V0 = V.copy()  # rest shape (flat at reset): sheet-plane coordinates for the edge distance
        e1, e2 = V0[1] - V0[0], V0[8] - V0[0]
        self.uv = np.c_[(V0 - V0[0]) @ (e1 / np.linalg.norm(e1)), (V0 - V0[0]) @ (e2 / np.linalg.norm(e2))]
        self.side_len = float(self.uv[:, 0].max())
        self.prev = {}
        self.open = {}  # geom -> its latest crossing, whose depth on the new side is still being tracked
        self.home = {}  # geom -> the side of the sheet it first came within 2 mm of
        self.s = dict(
            crossings=[],
            pen_finger_table=0.0, pen_sheet_table=0.0, pen_finger_sheet=0.0, housing_sheet_n=0.0,
            under_geo={k: 0.0 for k in DEEP_M}, last_deep_tip={k: -1.0 for k in DEEP_M}, via_through={k: False for k in DEEP_M},
            under_loose=0.0, hold_n=0, clamp_frames=0, skewer={k: 0 for k in DEEP_M},
            lift_frames={k: 0 for k in LIFT_Z}, sheet_table_hold=0, gap=[], housing_frac=[],
            side_l=[], side_r=[])

    def substep(self):
        env, m, d, s = self.env, self.env.model, self.env.data, self.s
        ph = env.phase_at(d.time)
        if ph < 1:
            return
        V = d.flexvert_xpos
        self.crossing_check(V, d, ph)
        side = {"L": [0.0, 0.0], "R": [0.0, 0.0], "tip": [0.0, 0.0]}  # [sum f*side, sum f]
        deepest = {"L": 0.0, "R": 0.0, "tip": 0.0}
        tip_down = 0.0
        tip_f = 0.0
        housing_f = finger_f = 0.0
        sheet_table = False
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom
            pen = max(0.0, -c.dist)
            if self.table in (g1, g2):
                g = g2 if g1 == self.table else g1
                if g < 0:
                    s["pen_sheet_table"] = max(s["pen_sheet_table"], pen)
                    sheet_table = True
                elif g in self.left or g in self.right:
                    s["pen_finger_table"] = max(s["pen_finger_table"], pen)
                continue
            if not (g1 < 0 or g2 < 0):
                continue
            g = g2 if g1 < 0 else g1
            mujoco.mj_contactForce(m, d, i, self.f6)
            f = abs(self.f6[0])
            if g in self.housing:
                housing_f += f
                s["housing_sheet_n"] = max(s["housing_sheet_n"], f)
                continue
            if g not in self.left and g not in self.right:
                continue
            finger_f += f
            s["pen_finger_sheet"] = max(s["pen_finger_sheet"], pen)
            e = c.elem[1] if g1 >= 0 else c.elem[0]
            if e < 0:
                continue
            a, b, cc = V[self.elem[e]]
            n = np.cross(b - a, cc - a) * self.flip
            n /= np.linalg.norm(n) + 1e-12
            sd = float(np.sign((d.geom_xpos[g] - (a + b + cc) / 3) @ n))
            keys = ["L"] if g in self.left else (["R", "tip"] if g in self.tip else ["R"])
            for k in keys:
                side[k][0] += f * sd
                side[k][1] += f
                deepest[k] = max(deepest[k], pen)
            if g in self.tip:
                tip_f += f
                normal = c.frame[:3] * (1.0 if g1 < 0 else -1.0)  # sheet -> finger, as the env's check
                tip_down += f * normal[2]
        if ph == CLOSE:
            if tip_f > MIN_F and tip_down / tip_f < -self.env.ok.scoop_normal_z:
                s["under_loose"] += self.dt
            for k in DEEP_M:
                if deepest["tip"] > k:
                    s["last_deep_tip"][k] = d.time
                elif side["tip"][1] > MIN_F and side["tip"][0] / side["tip"][1] < -0.5:
                    last = s["last_deep_tip"][k]
                    if s["under_geo"][k] == 0.0 and last >= 0 and d.time - last < 0.2:
                        s["via_through"][k] = True
                    s["under_geo"][k] += self.dt
        if ph == HOLD:
            s["hold_n"] += 1
            sl = side["L"][0] / side["L"][1] if side["L"][1] > MIN_F else 0.0
            sr = side["R"][0] / side["R"][1] if side["R"][1] > MIN_F else 0.0
            s["side_l"].append(sl)
            s["side_r"].append(sr)
            if abs(sl) >= 0.6 and abs(sr) >= 0.6 and sl * sr < 0:
                s["clamp_frames"] += 1
            for k in DEEP_M:
                s["skewer"][k] += max(deepest["L"], deepest["R"]) > k
            zmin = float(V[:, 2].min()) - self.table_z
            for k in LIFT_Z:
                s["lift_frames"][k] += zmin > k
            s["sheet_table_hold"] += sheet_table
            ee = d.site_xpos[env.site]
            s["gap"].append(float(np.linalg.norm(V.mean(axis=0) - ee)))
            tot = housing_f + finger_f
            s["housing_frac"].append(housing_f / tot if tot > 0 else 1.0)

    def crossing_check(self, V, d, ph):
        T = V[self.elem]
        cen = T.mean(axis=1)
        for g, kind in self.track.items():
            p = d.geom_xpos[g]
            k = int(np.argmin(np.linalg.norm(cen - p, axis=1)))
            a, b, c = T[k]
            n = np.cross(b - a, c - a) * self.flip
            n /= np.linalg.norm(n) + 1e-12
            h = float((p - cen[k]) @ n)
            prev = self.prev.get(g)
            self.prev[g] = (h, k)
            if g not in self.home and abs(h) < CROSS_NEAR_M:
                self.home[g] = int(np.sign(h))
            ev = self.open.get(g)
            if ev is not None and abs(h) < 0.02:
                ev["depth_mm"] = max(ev["depth_mm"], round(1e3 * ev["sign"] * h, 2))
            if prev is None or abs(h) > CROSS_NEAR_M or abs(prev[0]) > CROSS_NEAR_M or np.sign(h) == np.sign(prev[0]):
                continue
            if k not in self.nbr[prev[1]]:
                continue  # nearest triangle jumped (a fold), not a pass through one patch
            q = p - h * n  # projection onto the triangle's plane; barycentric weights give the rest-shape point
            M = np.c_[b - a, c - a]
            w12 = np.linalg.lstsq(M, q - a, rcond=None)[0]
            w = np.r_[1 - w12.sum(), w12]
            if w.min() < -0.05:
                continue  # beyond the triangle: around an edge or a fold
            u, v = w @ self.uv[self.elem[k]]
            edge = min(u, v, self.side_len - u, self.side_len - v)
            if edge > EDGE_M:
                ev = dict(t=round(float(d.time), 3), phase=int(ph), geom=int(g), finger=kind,
                          edge_mm=round(1e3 * float(edge), 1), sign=int(np.sign(h)), depth_mm=round(1e3 * abs(h), 2),
                          away=int(np.sign(h)) != self.home.get(g, -int(np.sign(h))))
                self.s["crossings"].append(ev)
                self.open[g] = ev

    def result(self):
        s = self.s
        n = max(s["hold_n"], 1)
        gap = np.array(s["gap"]) if s["gap"] else np.array([np.inf])
        held_together = float(gap.max() - gap.min()) <= GAP_DRIFT_M
        by_fingers = float(np.median(s["housing_frac"])) < 0.5 if s["housing_frac"] else False
        no_table = s["sheet_table_hold"] == 0
        clamp_frac = s["clamp_frames"] / n
        return dict(
            crossings=s["crossings"],
            violations=dict(pen_finger_table_mm=1e3 * s["pen_finger_table"], pen_sheet_table_mm=1e3 * s["pen_sheet_table"],
                            pen_finger_sheet_mm=1e3 * s["pen_finger_sheet"], housing_sheet_max_n=s["housing_sheet_n"]),
            under_geo_s={str(k): v for k, v in s["under_geo"].items()},
            via_through={str(k): v for k, v in s["via_through"].items()},
            under_loose_s=s["under_loose"],
            clamp_frac=clamp_frac,
            side_l_median=float(np.median(s["side_l"])) if s["side_l"] else 0.0,
            side_r_median=float(np.median(s["side_r"])) if s["side_r"] else 0.0,
            skewer_frac={str(k): v / n for k, v in s["skewer"].items()},
            lift_frac={str(k): v / n for k, v in s["lift_frames"].items()},
            no_sheet_table_in_hold=no_table, held_together=held_together, gap_drift_mm=1e3 * float(gap.max() - gap.min()),
            by_fingers=by_fingers)


def labels(a, dm=DEEP_M[1], ts=SCOOP_S[1], cf=CLAMP_FRAC[1], lz=LIFT_Z[1], tm=THROUGH_M[1]):
    """Geometric labels at one threshold setting (defaults: the middle values)."""
    scooped = a["under_geo_s"][str(dm)] >= ts
    clamped = a["clamp_frac"] >= cf
    lifted = (a["lift_frac"][str(lz)] >= 0.999 and a["no_sheet_table_in_hold"] and a["held_together"] and a["by_fingers"])
    skewered = a["skewer_frac"][str(dm)] > 0.5
    through = [x for x in a["crossings"] if x["away"] and x["depth_mm"] >= 1e3 * tm]
    anchor_through = any(x["finger"] == "anchor" for x in through)
    tip_through = any(x["finger"] == "tip" for x in through)
    scooped = scooped and not tip_through
    # with the anchor through the sheet, a clamp is the right finger on the underside, the anchor where it ends up
    clamped_lenient = clamped or (anchor_through and a["side_r_median"] <= -0.6)
    base = scooped and lifted and not skewered and not tip_through
    strict = base and clamped and not anchor_through
    lenient = base and clamped_lenient
    return dict(scooped=scooped, clamped=clamped, lifted=lifted, skewered=skewered, crossed=bool(through),
                anchor_through=anchor_through, tip_through=tip_through, success_strict=strict, success=lenient)


def _init():
    global ENV
    ENV = ScoopEnv()
    ENV.auditor = Auditor(ENV)


def audit_episode(row):
    env = ENV
    env.reset(seed=row["seed"], options=dict(perturb=row["perturb"]))
    env.auditor.reset()
    ctrl = make_controller(row["ctrl"], **row["gains"])
    ctrl.reset(env)
    t0 = time.time()
    while True:
        _, _, term, trunc, info = env.step(ctrl.act(env))
        if term or trunc:
            break
    a = env.auditor.result()
    return dict(ctrl=row["ctrl"], seed=row["seed"], stored=dict(success=row["success"], **row["checks"]),
                replay=dict(success=info["success"], **info["checks"]), reproduced=info["checks"] == row["checks"],
                along=info["metrics"]["along"], under_s=info["metrics"]["under_s"],
                hold_min_grip_n=info["metrics"]["hold_min_grip_n"], audit=a, geo=labels(a), wall_s=time.time() - t0)


def cmd_run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (s1.OUT / "combined_realistic.jsonl").read_text().splitlines()]
    if args.seeds:
        rows = [r for r in rows if f"{r['ctrl']}:{r['seed']}" in args.seeds]
    path = OUT / (args.out or "audit.jsonl")
    done = set()
    if path.exists():
        done = {(r["ctrl"], r["seed"]) for r in map(json.loads, path.read_text().splitlines())}
    todo = [r for r in rows if (r["ctrl"], r["seed"]) not in done]
    print(f"{path.name}: {len(todo)} episodes ({len(done)} done)", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(min(args.workers, max(len(todo), 1)), _init) as pool, path.open("a") as f:
        for i, r in enumerate(pool.imap_unordered(audit_episode, todo, chunksize=1)):
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    print(f"  done in {time.time() - t0:.0f}s", flush=True)


def wilson(k, n):
    return s1.wilson(k, n)


def mcnemar(a, b):
    """Exact two-sided McNemar on paired booleans: (only a, only b, p)."""
    from scipy.stats import binomtest
    x = sum(i and not j for i, j in zip(a, b))
    y = sum(j and not i for i, j in zip(a, b))
    return x, y, (binomtest(x, x + y).pvalue if x + y else 1.0)


def load():
    rows = [json.loads(line) for line in (OUT / "audit.jsonl").read_text().splitlines()]
    perturb = {(r["ctrl"], r["seed"]): r["perturb"]
               for r in map(json.loads, (s1.OUT / "combined_realistic.jsonl").read_text().splitlines())}
    for r in rows:
        r["perturb"] = perturb[r["ctrl"], r["seed"]]
        r["geo"] = labels(r["audit"])  # current label rules on the stored audit data
    return sorted(rows, key=lambda r: (r["ctrl"], r["seed"]))


def cmd_report(args):
    rows = load()
    by = {c: R for c in s1.CTRLS if (R := [r for r in rows if r["ctrl"] == c])}
    rep = dict(episodes=len(rows), not_reproduced=[f"{r['ctrl']}:{r['seed']}" for r in rows if not r["reproduced"]],
               thresholds=dict(deep_m=DEEP_M, scoop_s=SCOOP_S, clamp_frac=CLAMP_FRAC, lift_z=LIFT_Z, through_m=THROUGH_M), ctrl={})
    combos = list(itertools.product(DEEP_M, SCOOP_S, CLAMP_FRAC, LIFT_Z, THROUGH_M))
    md = ["| Controller | Stored success | Audited success (95 % CI) | Range over 243 threshold settings | "
          "Strict: pass-through fails (range) | "
          "Stored pass, audit fail | Stored fail, audit pass | Skewered | Edge entry after deep contact (not scored) | Fingertip passed through (anchor / tip) | "
          "Fingertip embedded only |", "|" + "---|" * 11]
    for c, R in by.items():
        n = len(R)
        st = [r["stored"]["success"] for r in R]
        geo = [r["geo"]["success"] for r in R]
        lab = [[labels(r["audit"], *k) for r in R] for k in combos]
        rng = [sum(x["success"] for x in L) for L in lab]
        rng_strict = [sum(x["success_strict"] for x in L) for L in lab]
        strict = [r["geo"]["success_strict"] for r in R]
        checks = {}
        for k in ("scooped", "clamped", "lifted"):
            checks[k] = dict(both=sum(r["stored"][k] and r["geo"][k] for r in R),
                             stored_only=sum(r["stored"][k] and not r["geo"][k] for r in R),
                             audit_only=sum(r["geo"][k] and not r["stored"][k] for r in R),
                             neither=sum(not r["stored"][k] and not r["geo"][k] for r in R))
        v = {k: [r["audit"]["violations"][k] for r in R] for k in R[0]["audit"]["violations"]}
        rep["ctrl"][c] = dict(
            n=n, stored=sum(st), audited=sum(geo), audited_ci95=wilson(sum(geo), n), range=[min(rng), max(rng)],
            strict=sum(strict), strict_ci95=wilson(sum(strict), n), strict_range=[min(rng_strict), max(rng_strict)],
            stored_pass_audit_fail=sum(a and not b for a, b in zip(st, geo)),
            stored_fail_audit_pass=sum(b and not a for a, b in zip(st, geo)),
            skewered=sum(r["geo"]["skewered"] for r in R),
            crossed_anchor=sum(any(x["finger"] == "anchor" and x["away"] and x["depth_mm"] >= 1e3 * THROUGH_M[1]
                                   for x in r["audit"]["crossings"]) for r in R),
            crossed_tip=sum(any(x["finger"] == "tip" and x["away"] and x["depth_mm"] >= 1e3 * THROUGH_M[1]
                                for x in r["audit"]["crossings"]) for r in R),
            embedded=sum(bool(r["audit"]["crossings"]) and not r["geo"]["crossed"] for r in R),
            via_through=sum(r["audit"]["via_through"][str(DEEP_M[1])] for r in R),
            mixed_side_left=sum(abs(r["audit"]["side_l_median"]) < 0.6 and r["stored"]["lifted"] for r in R),
            checks=checks,
            violations={k: dict(median=float(np.median(x)), p99=float(np.percentile(x, 99)), max=float(max(x))) for k, x in v.items()})
        x = rep["ctrl"][c]
        lo, hi = x["audited_ci95"]
        md.append(f"| {c} | {x['stored']}/{n} ({100 * x['stored'] / n:.1f} %) | {x['audited']}/{n} ({100 * x['audited'] / n:.1f} %, "
                  f"{100 * lo:.1f}-{100 * hi:.1f}) | {100 * x['range'][0] / n:.1f}-{100 * x['range'][1] / n:.1f} % | "
                  f"{100 * x['strict'] / n:.1f} % ({100 * x['strict_range'][0] / n:.1f}-{100 * x['strict_range'][1] / n:.1f}) | "
                  f"{x['stored_pass_audit_fail']} | {x['stored_fail_audit_pass']} | {x['skewered']} | {x['via_through']} | "
                  f"{x['crossed_anchor']} / {x['crossed_tip']} | {x['embedded']} |")
    rep["paired"] = {}
    md += ["", "Paired (audited labels, headline / strict): only first / only second, exact McNemar p", ""]
    for a, b in [("C3", "C4"), ("C3", "C1"), ("C4", "C1"), ("C1", "C0"), ("C2", "C0")]:
        if a not in by or b not in by:
            continue
        x, y, p = mcnemar([r["geo"]["success"] for r in by[a]], [r["geo"]["success"] for r in by[b]])
        xs, ys, ps = mcnemar([r["geo"]["success_strict"] for r in by[a]], [r["geo"]["success_strict"] for r in by[b]])
        rep["paired"][f"{a}-{b}"] = dict(only_a=x, only_b=y, p=p, strict=dict(only_a=xs, only_b=ys, p=ps))
        md.append(f"- {a} vs {b}: {x} / {y}, p = {p:.3g}   |   strict {xs} / {ys}, p = {ps:.3g}")
    order = sorted(by, key=lambda c: -rep["ctrl"][c]["audited"])
    order_s = sorted(by, key=lambda c: -rep["ctrl"][c]["strict"])
    rep["ranking"] = dict(headline=order, strict=order_s, same=order == order_s)
    md += ["", f"Ranking, headline: {' > '.join(order)}; strict: {' > '.join(order_s)} "
               f"({'same' if order == order_s else 'DIFFERENT'})"]
    md += ["", "Per-check agreement (stored vs audit): both pass / stored only / audit only / neither", ""]
    for c, x in rep["ctrl"].items():
        md.append(f"- {c}: " + "; ".join(f"{k} {v['both']}/{v['stored_only']}/{v['audit_only']}/{v['neither']}"
                                         for k, v in x["checks"].items()))
    rep["bins"] = {}
    md += ["", "Disagreement rate (stored vs audited success) by perturbation tercile", ""]
    for key in ("mu_tip_paper", "young", "table_dz", "aim", "mu_paper_table"):
        vals = np.array([r["perturb"][key] for r in rows])
        edges = np.quantile(vals, [1 / 3, 2 / 3])
        cells = {}
        for c, R in by.items():
            dis = [[], [], []]
            for r in R:
                dis[int(np.searchsorted(edges, r["perturb"][key]))].append(r["stored"]["success"] != r["geo"]["success"])
            cells[c] = [float(np.mean(x)) if x else None for x in dis]
        rep["bins"][key] = dict(edges=edges.tolist(), rate=cells)
        md.append(f"- {key} (low / mid / high): " + "; ".join(
            f"{c} " + "/".join("-" if v is None else f"{100 * v:.0f}" for v in cells[c]) for c in by) + " %")
    md += ["", "Violations, max over episodes (mm or N): " + "; ".join(
        f"{c} finger-table {x['violations']['pen_finger_table_mm']['max']:.2f}, sheet-table "
        f"{x['violations']['pen_sheet_table_mm']['max']:.2f}, finger-sheet {x['violations']['pen_finger_sheet_mm']['max']:.2f}, "
        f"housing-sheet {x['violations']['housing_sheet_max_n']['max']:.3f}" for c, x in rep["ctrl"].items())]
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


CLIP_W, CLIP_H = 480, 360
VIEWS = [(0.14, 0, -6), (0.14, 180, -6), (0.2, 30, -55)]  # (distance, azimuth, elevation) around the fingertip


def render_clip(job):
    """Blind clip: three close views, sheet drawn 0.2 mm thick (render only), no labels but the clip id."""
    import cv2
    from trossen_arm_mujoco.src.scoop_planner import PHASES
    env, row, path = ENV, job["row"], job["path"]
    m, d = env.model, env.data
    m.vis.global_.offwidth, m.vis.global_.offheight = max(CLIP_W, m.vis.global_.offwidth), max(CLIP_H, m.vis.global_.offheight)
    rend, cam = mujoco.Renderer(m, CLIP_H, CLIP_W), mujoco.MjvCamera()
    env.reset(seed=row["seed"], options=dict(perturb=row["perturb"]))
    env.auditor.reset()
    ctrl = make_controller(row["ctrl"], **row["gains"])
    ctrl.reset(env)
    radius = float(m.flex_radius[0])
    frames = []
    while True:
        _, _, term, trunc, info = env.step(ctrl.act(env))
        ph = env.phase_at(d.time)
        if ph >= 1 and env.steps % 2 == 0:  # from the descent, every other control step
            ee = d.site_xpos[env.site]
            views = []
            m.flex_radius[0] = 2e-4
            for dist, az, el in VIEWS:
                cam.lookat[:] = [ee[0], ee[1], max(ee[2] - 0.012, 0.01)]
                cam.distance, cam.azimuth, cam.elevation = dist, az, el
                rend.update_scene(d, cam)
                rend.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                views.append(rend.render()[:, :, ::-1].copy())
            m.flex_radius[0] = radius
            img = np.hstack(views)
            cv2.putText(img, f"{job['id']}   t = {d.time:4.1f} s   {PHASES[ph]}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
            frames.append(img)
        if term or trunc:
            break
    rend.close()
    frames += [frames[-1]] * 25
    raw = path + ".raw.mp4"
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), 12.5, (frames[0].shape[1], frames[0].shape[0]))
    for f in frames:
        vw.write(f)
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
                    "-movflags", "+faststart", path], check=True)
    os.unlink(raw)
    return job["id"], info["checks"] == row["checks"]


def cmd_clips(args):
    """Stratified sample per controller: audit-vs-stored disagreements first, then ambiguous cases, then
    agreements; shuffled under neutral ids. The key (which episode, both labels) goes to clips_key.json."""
    rows = load()
    stored = {(r["ctrl"], r["seed"]): r for r in map(json.loads, (s1.OUT / "combined_realistic.jsonl").read_text().splitlines())}
    rnd = random.Random(0)
    pick = []
    for c in s1.CTRLS:
        R = [r for r in rows if r["ctrl"] == c]
        if not R:
            continue
        dis = [r for r in R if r["stored"]["success"] != r["geo"]["success"]]
        amb = [r for r in R if r not in dis and (r["geo"]["skewered"] or r["geo"]["crossed"] or r["audit"]["via_through"][str(DEEP_M[1])]
                                                   or (abs(r["audit"]["side_l_median"]) < 0.6 and r["stored"]["lifted"]))]
        agree = [r for r in R if r not in dis and r not in amb]
        rnd.shuffle(dis), rnd.shuffle(amb), rnd.shuffle(agree)
        k_dis = min(len(dis), args.n // 2)
        k_amb = min(len(amb), max(1, args.n // 8))
        take = [("disagree", r) for r in dis[:k_dis]] + [("ambiguous", r) for r in amb[:k_amb]]
        ok_s = [r for r in agree if r["geo"]["success"]]
        ok_f = [r for r in agree if not r["geo"]["success"]]
        rest = args.n - len(take)
        take += [("agree", r) for r in ok_s[: (rest + 1) // 2] + ok_f[: rest // 2]]
        pick += take
    rnd.shuffle(pick)
    cdir = OUT / "clips"
    cdir.mkdir(parents=True, exist_ok=True)
    key, jobs = [], []
    for i, (kind, r) in enumerate(pick, 1):
        cid = f"clip{i:03d}"
        key.append(dict(id=cid, ctrl=r["ctrl"], seed=r["seed"], kind=kind, stored=r["stored"], audit=r["geo"]))
        jobs.append(dict(id=cid, row=stored[r["ctrl"], r["seed"]], path=str(cdir / f"{cid}.mp4")))
    (OUT / "clips_key.json").write_text(json.dumps(key, indent=1))
    (cdir / "labels.csv").write_text("clip,scooped (y/n/?),clamped (y/n/?),lifted (y/n/?),notes\n"
                                     + "".join(f"{k['id']},,,,\n" for k in key))
    jobs = [j for j in jobs if not os.path.exists(j["path"])]
    t0 = time.time()
    with mp.get_context("fork").Pool(min(args.workers, max(len(jobs), 1)), _init) as pool:
        for cid, ok in pool.imap_unordered(render_clip, jobs, chunksize=1):
            if not ok:
                print(f"  {cid}: replay did not reproduce the stored checks", flush=True)
    print(f"{len(jobs)} clips in {time.time() - t0:.0f}s -> {cdir}", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=s1.WORKERS)
    r.add_argument("--seeds", nargs="*", help="ctrl:seed pairs, default all 2000")
    r.add_argument("--out")
    sub.add_parser("report")
    c = sub.add_parser("clips")
    c.add_argument("--n", type=int, default=8, help="clips per controller")
    c.add_argument("--workers", type=int, default=s1.WORKERS)
    args = p.parse_args()
    {"run": cmd_run, "report": cmd_report, "clips": cmd_clips}[args.cmd](args)


if __name__ == "__main__":
    main()
