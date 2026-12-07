"""Geometric audit of the scoop's success checks (docs/stage1_v2.md, "Audit of the success checks").

The env's stored checks read contact-force directions, which flip when a finger sinks past the sheet's
mid-plane. The Auditor hooks ScoopEnv's per-substep metrics and records, from geometry, which side of
the sheet each finger touches, fingertip crossings through the sheet, how long the tip is under the
sheet in the close, the clamp and lift in the hold, and penetration. labels() turns one episode's
record into the audited checks; headline() is the success used by protocol v3
(SCOOP_SUCCESS=audited in ScoopEnv). The full description of each label is in
scripts/stage1_v2_audit.py, which runs the audit on Stage 1 v2's test set.
"""

from __future__ import annotations

import mujoco
import numpy as np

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
        self.side_now = (0.0, 0.0)  # force-weighted side of the left and right finger at the last substep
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
        # every triangle's centroid and unit normal (top face at rest) once per substep, shared below
        T = V[self.elem]
        cen = T.mean(axis=1)
        N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]) * self.flip
        N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12
        self.crossing_check(T, cen, N, d, ph)
        side = {"L": [0.0, 0.0], "R": [0.0, 0.0], "tip": [0.0, 0.0]}  # [sum f*side, sum f]
        deepest = {"L": 0.0, "R": 0.0, "tip": 0.0}
        tip_down = 0.0
        tip_f = 0.0
        housing_f = finger_f = 0.0
        sheet_table = False
        nc = d.ncon
        if nc:
            con = d.contact
            G, dist, E, frame = con.geom[:nc].tolist(), con.dist[:nc].tolist(), con.elem[:nc].tolist(), con.frame[:nc]
        xpos = d.geom_xpos
        for i in range(nc):
            g1, g2 = G[i]
            pen = max(0.0, -dist[i])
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
            if g in self.housing:
                mujoco.mj_contactForce(m, d, i, self.f6)
                f = abs(self.f6[0])
                housing_f += f
                s["housing_sheet_n"] = max(s["housing_sheet_n"], f)
                continue
            if g not in self.left and g not in self.right:
                continue
            mujoco.mj_contactForce(m, d, i, self.f6)
            f = abs(self.f6[0])
            finger_f += f
            s["pen_finger_sheet"] = max(s["pen_finger_sheet"], pen)
            e = E[i][1] if g1 >= 0 else E[i][0]
            if e < 0:
                continue
            sd = float(np.sign((xpos[g] - cen[e]) @ N[e]))
            keys = ["L"] if g in self.left else (["R", "tip"] if g in self.tip else ["R"])
            for k in keys:
                side[k][0] += f * sd
                side[k][1] += f
                deepest[k] = max(deepest[k], pen)
            if g in self.tip:
                tip_f += f
                tip_down += f * float(frame[i, 2]) * (1.0 if g1 < 0 else -1.0)  # sheet -> finger, as the env's check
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
        sl = side["L"][0] / side["L"][1] if side["L"][1] > MIN_F else 0.0
        sr = side["R"][0] / side["R"][1] if side["R"][1] > MIN_F else 0.0
        self.side_now = (sl, sr)
        if ph == HOLD:
            s["hold_n"] += 1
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

    def crossing_check(self, T, cen, N, d, ph):
        for g, kind in self.track.items():
            p = d.geom_xpos[g]
            k = int(np.argmin(np.linalg.norm(cen - p, axis=1)))
            a, b, c = T[k]
            n = N[k]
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

    def running(self, dm=DEEP_M[1], ts=SCOOP_S[1], tm=THROUGH_M[1]):
        """The audit so far, for rewards during an episode: underside time in the close, pass-throughs
        so far (depth on the new side up to now), and the fingers' sides at the last substep."""
        s = self.s
        through = [x for x in s["crossings"] if x["away"] and x["depth_mm"] >= 1e3 * tm]
        tip_through = any(x["finger"] == "tip" for x in through)
        return dict(under_s=s["under_geo"][dm], scooped=s["under_geo"][dm] >= ts and not tip_through,
                    anchor_through=any(x["finger"] == "anchor" for x in through), tip_through=tip_through,
                    side_l=self.side_now[0], side_r=self.side_now[1])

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


def clamped_headline(a, lab):
    """The headline clamp: with the anchor through the sheet, the right finger on the underside is enough."""
    return bool(lab["clamped"] or (lab["anchor_through"] and a["side_r_median"] <= -0.6))


def headline(a, unstable=False):
    """(success, checks) under the headline scoring at the default thresholds, as protocol v3 uses them."""
    lab = labels(a)
    checks = dict(lifted=lab["lifted"], scooped=lab["scooped"], clamped=clamped_headline(a, lab))
    return bool(lab["success"] and not unstable), checks
