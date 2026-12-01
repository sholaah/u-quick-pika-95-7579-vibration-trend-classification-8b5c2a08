#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from each .in
file in MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...}
to the matching .out file in MAKEFUN_OUTPUT_DIR. Stdlib only, fully
deterministic: no randomness, no wall clock, fixed iteration order.

Method (log10 amplitudes, where the structure lives):
  1. Floor filter: inactive periods log very low floor readings (~0.02-0.12
     while active baselines sit above ~0.15). The split is the largest gap
     in the sorted log-values inside the floor band, falling back to -0.85.
     Readings below the floor are inactive, never active, even as
     singletons; glitches are anomalous values among active readings.
  2. Rules A/B: fewer than 15 active readings, or an active span under 14
     days, is insufficient_data.
  3. The clean active series is binned (medians, ~90 time bins). Three
     models compete on weighted SSE: a step (two levels), a hinge (flat
     then rising) and a spike (elevated middle, recovered ends).
  4. A surviving change is refitted with a continuous two-breakpoint
     model (flat, ramp, flat-or-rising): a short ramp to a plateau is a
     step, a long ramp or one that keeps climbing is a rise, and the
     first breakpoint is the onset. A single hinge misplaces the onset
     on curved (two-stage / accelerating / slowing) rises.
  5. A detected change must be confirmed: >=6 readings strictly before
     onset spanning >=10 days and >=7 at/after onset spanning >=14 days,
     else insufficient_data. Onset is the first breakpoint for a rise,
     and the midpoint between the bracketing readings at the mid-level
     crossing for a step or a spike.
"""
import json
import math
import os


def med(a):
    a = sorted(a)
    n = len(a)
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def wmean(ws, xs):
    return sum(w * x for w, x in zip(ws, xs)) / sum(ws)


def wsse(ws, xs, m):
    return sum(w * (x - m) ** 2 for w, x in zip(ws, xs))


def classify(t, v):
    y = [math.log10(x) for x in v]
    n = len(t)
    # --- floor filter -------------------------------------------------
    ys = sorted(y)
    thr = -0.85
    bg, bj = 0.0, -1
    for j in range(n - 1):
        g = ys[j + 1] - ys[j]
        if ys[j] < -0.85 and g >= 0.19 and g > bg:
            bg, bj = g, j
    if bj >= 0:
        thr = 0.5 * (ys[bj] + ys[bj + 1])
    act = [yy > thr for yy in y]
    idx = [i for i in range(n) if act[i]]
    # --- rules A / B --------------------------------------------------
    if len(idx) < 15 or t[idx[-1]] - t[idx[0]] < 14.0:
        return "insufficient_data", None
    # --- glitch values ------------------------------------------------
    bad = set()
    for k in range(1, len(idx) - 1):
        a, b, c = y[idx[k - 1]], y[idx[k]], y[idx[k + 1]]
        if abs(b - a) > 0.35 and abs(b - c) > 0.35 and abs(a - c) < 0.2:
            bad.add(idx[k])
    cl = [(t[i], y[i]) for i in idx if i not in bad]
    if len(cl) < 8:
        cl = [(t[i], y[i]) for i in idx]
    # --- robust noise scale from successive differences --------------
    # (a global MAD would measure the trend itself on a rising series)
    dd = [abs(cl[k + 1][1] - cl[k][1]) for k in range(len(cl) - 1)]
    sig = max(0.02, 1.048 * med(dd))
    need = max(2.5 * sig, 0.06)
    # --- time bins (median per bin) -----------------------------------
    t0, t1 = cl[0][0], cl[-1][0]
    span = t1 - t0
    if span <= 0:
        return "no_change", None
    nb = 90
    wdt = span / nb
    bins = {}
    for tt, yy in cl:
        b = min(nb - 1, int((tt - t0) / wdt))
        bins.setdefault(b, []).append((tt, yy))
    tc = [med([tt for tt, _ in bins[b]]) for b in sorted(bins)]
    z = [med([yy for _, yy in bins[b]]) for b in sorted(bins)]
    w = [float(len(bins[b])) for b in sorted(bins)]
    m = len(tc)
    if m < 6:
        tc = [tt for tt, _ in cl]
        z = [yy for _, yy in cl]
        w = [1.0] * len(cl)
        m = len(tc)
    # prefix sums for O(1) segment means / SSE
    pw, pwz, pwz2 = [0.0], [0.0], [0.0]
    for wi, zi in zip(w, z):
        pw.append(pw[-1] + wi)
        pwz.append(pwz[-1] + wi * zi)
        pwz2.append(pwz2[-1] + wi * zi * zi)

    def seg(a, b):
        ww = pw[b] - pw[a]
        if ww <= 0:
            return 0.0, 0.0
        mm = (pwz[b] - pwz[a]) / ww
        ss = (pwz2[b] - pwz2[a]) - ww * mm * mm
        return mm, max(ss, 0.0)

    mall, sse0 = seg(0, m)
    # --- step scan -----------------------------------------------------
    # (a confirmed change needs >=10d before onset and >=14d after it)
    bs, bj = sse0, -1
    for j in range(3, m - 2):
        if tc[j] - tc[0] < 10.0 or tc[-1] - tc[j] < 14.0:
            continue
        _, s1 = seg(0, j)
        _, s2 = seg(j, m)
        if s1 + s2 < bs:
            bs, bj = s1 + s2, j
    mpre, mpost = seg(0, bj)[0], seg(bj, m)[0]
    dstep = mpost - mpre
    # --- hinge scan (flat, then rising) -------------------------------
    taus = [tc[j] for j in range(3, m - 2)
            if tc[j] - tc[0] >= 10.0 and tc[-1] - tc[j] >= 14.0]
    hf = hfit(tc, z, w, taus, 1)
    bh, th, bh_slope = (hf[0], hf[1], hf[3]) if hf else (sse0, tc[0], 0.0)
    # --- quadratic hinge scan (flat, then accelerating) ----------------
    qf = hfit(tc, z, w, taus, 2)
    # --- spike scan (elevated middle, recovered ends) -----------------
    bk, sk, ek = sse0, -1, -1
    for s in range(3, m - 4):
        if tc[s] - tc[0] < 10.0:
            continue
        for e in range(s + 2, m - 2):
            if tc[e - 1] - tc[s] < 2.0 or tc[-1] - tc[e - 1] < 14.0:
                continue
            _, so = seg(0, s)
            _, sm = seg(s, e)
            _, se = seg(e, m)
            # outside = pre + post combined
            wo = pw[s] - pw[0] + pw[m] - pw[e]
            if wo <= 0:
                continue
            mo = ((pwz[s] - pwz[0]) + (pwz[m] - pwz[e])) / wo
            sso = (pwz2[s] - pwz2[0] + pwz2[m] - pwz2[e]) - wo * mo * mo
            tot = max(sm + sso, 0.0)
            if tot < bk:
                bk, sk, ek = tot, s, e
    dspi = 0.0
    if sk >= 0:
        dspi = seg(sk, ek)[0] - seg(0, sk)[0]
    # --- decide ---------------------------------------------------------
    pre_lvl = med(z[: max(3, m // 4)])
    end_lvl = med(z[-3:])
    label, onset = "no_change", None
    step_ok = bj >= 0 and dstep > 0 and dstep >= need and bs < 0.85 * sse0
    hing_ok = bh_slope > 0 and bh_slope * (tc[-1] - th) >= need and bh < 0.85 * sse0
    spik_ok = sk >= 0 and dspi >= need and bk < 0.85 * sse0
    spik_ret = False
    if spik_ok:
        peak = seg(sk, ek)[0]
        spik_ret = end_lvl <= pre_lvl + 0.5 * (peak - pre_lvl)
    if spik_ok and spik_ret and bk <= 1.05 * min(bs, bh):
        label = "spike_recovery"
        onset = cross_onset(cl, pre_lvl, seg(sk, ek)[0], tc[sk] - 3.0)
    elif step_ok or hing_ok:
        # two-breakpoint continuous fit: flat, ramp, then flat-or-rising.
        # A step is a short ramp to a plateau; a rise is a long ramp or one
        # that keeps climbing after the ramp. The first breakpoint is the
        # onset, which a single hinge misplaces on curved (two-stage /
        # accelerating / slowing) rises.
        r2 = twobp(tc, z, w)
        if r2 is not None:
            _, t1, t2, _a, _s1, s2 = r2
            # Step or rise? Measure the transition directly on the smoothed
            # series: how long the level takes to go from near the old level
            # to near the new one. A step crosses in a day or two; a rise
            # takes weeks. (A flexible two-breakpoint fit cannot be trusted
            # for this: it smears steps into long near-flat ramps by
            # fitting pre-period wiggles.) Thresholds sit a noise margin
            # inside the two levels so bin noise cannot trigger them, and
            # the start of the transition is walked back from the 90%
            # crossing over the sustained elevation, so an early restart
            # transient cannot stretch the measured duration.
            margin = min(0.25 * dstep, 2.0 * sig)
            lo10 = mpre + margin
            hi90 = mpost - margin
            k90 = None
            for k in range(m):
                if z[k] > hi90 and (k + 1 >= m or med(z[k:k + 2]) > hi90):
                    k90 = k
                    break
            dur = 0.0
            if k90 is not None:
                j = k90
                while j > 0:
                    if z[j - 1] > lo10:
                        j -= 1
                    elif j - 2 >= 0 and z[j - 2] > lo10:
                        j -= 2
                    else:
                        break
                dur = tc[k90] - tc[j]
            if dur > 5.0:
                label = "sustained_rise"
                onset = rise_onset(tc, z, w, th, t1, t2, bh, qf, pre_lvl,
                                  end_lvl)
            else:
                label = "step_stable"
                onset = cross_onset(cl, mpre, mpost,
                                    tc[bj - 1] - 2.0 if bj > 0 else tc[0])
        elif hing_ok and bh <= 1.02 * bs:
            label = "sustained_rise"
            onset = rise_onset(tc, z, w, th, th, th, bh, qf, pre_lvl,
                              end_lvl)
        else:
            label = "step_stable"
            onset = cross_onset(cl, mpre, mpost,
                                tc[bj - 1] - 2.0 if bj > 0 else tc[0])
    if label == "no_change":
        return "no_change", None
    # --- confirmation: enough readings on both sides of onset ---------
    pre_n = [i for i in idx if t[i] < onset]
    post_n = [i for i in idx if t[i] >= onset]
    if (len(pre_n) < 6 or len(post_n) < 7
            or (pre_n and t[pre_n[-1]] - t[pre_n[0]] < 10.0)
            or (post_n and t[post_n[-1]] - t[post_n[0]] < 14.0)):
        return "insufficient_data", None
    if label == "spike_recovery":
        # post-onset group must show elevation AND recovery
        pk = max(z[k] for k in range(m) if tc[k] >= onset) if any(
            tc[k] >= onset for k in range(m)) else pre_lvl
        if pk - pre_lvl < need or end_lvl > pre_lvl + 0.5 * (pk - pre_lvl):
            return "insufficient_data", None
    onset = min(max(onset, t[0]), t[-1])
    return label, onset


def rise_onset(tc, z, w, th, t1, t2, bh, qf, pre, end):
    """Onset of a sustained rise. The single-hinge, two-breakpoint, local
    hinge and back-extrapolation estimators all skew early on slow /
    two-stage rises (the pre-onset drift looks like the rise starting),
    so the onset is the LATEST of them; on a genuinely accelerating rise
    the quadratic hinge breakpoint is used instead, but only when it
    agrees with the two-breakpoint fit (a quadratic hinge on a linear or
    concave rise lands far earlier than every other estimator)."""
    m = len(tc)
    est = [th, t1]
    # local hinge on the transition window [t1-10, t2+15]
    lo = [k for k in range(m) if t1 - 10.0 <= tc[k] <= t2 + 15.0]
    if len(lo) >= 8:
        lf = hfit([tc[k] for k in lo], [z[k] for k in lo],
                  [w[k] for k in lo], [tc[k] for k in lo[2:-2]], 1)
        if lf:
            est.append(lf[1])
    # back-extrapolation: fit a line just after the first sustained
    # crossing of pre + 30% of the rise, extend it back to the pre-level
    amp = end - pre
    ci = None
    for k in range(m):
        if z[k] > pre + 0.3 * amp and k + 2 < m and \
                med(z[k:k + 3]) > pre + 0.2 * amp:
            ci = k
            break
    if ci is not None:
        win = [k for k in range(m) if tc[ci] <= tc[k] <= tc[ci] + 15.0]
        if len(win) >= 4:
            sw = sx = sxx = sy = sxy = 0.0
            for k in win:
                sw += w[k]
                sx += w[k] * tc[k]
                sxx += w[k] * tc[k] * tc[k]
                sy += w[k] * z[k]
                sxy += w[k] * tc[k] * z[k]
            det = sw * sxx - sx * sx
            if det > 1e-12:
                b = (sw * sxy - sx * sy) / det
                a = (sy - b * sx) / sw
                if b > 0.005:
                    est.append(min(max((pre - a) / b, tc[0]), tc[ci]))
    onset = max(est)
    if qf is not None and abs(qf[1] - t1) <= 11.0:
        # The quadratic hinge agrees with the two-breakpoint fit: the rise
        # is genuinely accelerating, and the quadratic breakpoint is the
        # onset the linear estimators place too late. (A quadratic hinge
        # on a linear or concave rise lands far earlier than every other
        # estimator, so agreement is required before trusting it.)
        onset = qf[1]
    return onset


def cross_onset(cl, lo, hi, t_from):
    """Midpoint between the bracketing clean readings at the mid-level,
    searching only from t_from (near the detected change, so an early
    restart transient cannot be mistaken for the onset)."""
    if hi <= lo:
        return cl[0][0]
    mid = 0.5 * (lo + hi)
    k0 = 0
    while k0 < len(cl) and cl[k0][0] < t_from:
        k0 += 1
    for k in range(max(1, k0), len(cl)):
        if cl[k][1] > mid and cl[k - 1][1] <= mid:
            if k + 2 < len(cl) and cl[k + 1][1] > mid and cl[k + 2][1] > mid:
                return 0.5 * (cl[k - 1][0] + cl[k][0])
    for k in range(max(1, k0), len(cl)):
        if cl[k][1] > mid:
            return 0.5 * (cl[k - 1][0] + cl[k][0])
    return cl[-1][0]


def hfit(tc, z, w, taus, pw=1):
    """Least-squares hinge fit y = a + b * max(0, t - tau) ** pw over the
    binned series, scanning tau. Returns (sse, tau, a, b) or None."""
    best = None
    for tau in taus:
        su = sx = sxx = sy = sxy = sw = 0.0
        for k in range(len(tc)):
            u = tc[k] - tau
            if u < 0:
                u = 0.0
            elif pw == 2:
                u = u * u
            sw += w[k]
            sx += w[k] * u
            sxx += w[k] * u * u
            sy += w[k] * z[k]
            sxy += w[k] * u * z[k]
        det = sw * sxx - sx * sx
        if det <= 1e-12:
            continue
        b = (sw * sxy - sx * sy) / det
        a = (sy - b * sx) / sw
        ss = 0.0
        for k in range(len(tc)):
            u = tc[k] - tau
            if u < 0:
                u = 0.0
            elif pw == 2:
                u = u * u
            r = z[k] - a - b * u
            ss += w[k] * r * r
        if best is None or ss < best[0]:
            best = (ss, tau, a, b)
    return best


def twobp(tc, z, w):
    """Continuous piecewise-linear fit with two breakpoints on the binned
    series: flat, ramp, then flat-or-rising. A step is a short ramp to a
    plateau; a rise is a long ramp or one that keeps climbing afterwards.
    Returns (sse, tau1, tau2, level, slope1, slope2) or None. Prefix sums
    make each breakpoint pair O(1); the 3x3 normal equations are solved
    by Cramer, skipping near-singular (almost collinear) pairs."""
    m = len(tc)
    p0, p1, p2, q0, q1, r2 = [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]
    for k in range(m):
        p0.append(p0[-1] + w[k])
        p1.append(p1[-1] + w[k] * tc[k])
        p2.append(p2[-1] + w[k] * tc[k] * tc[k])
        q0.append(q0[-1] + w[k] * z[k])
        q1.append(q1[-1] + w[k] * tc[k] * z[k])
        r2.append(r2[-1] + w[k] * z[k] * z[k])
    best = None
    for i1 in range(3, m - 3):
        t1 = tc[i1]
        if t1 - tc[0] < 10.0:
            continue
        for i2 in range(i1 + 1, m - 2):
            t2 = tc[i2]
            if t2 - t1 < 2.0 or tc[-1] - t2 < 5.0:
                continue
            sw = p0[m]
            su1 = (p1[m] - p1[i1]) - t1 * (p0[m] - p0[i1])
            su2 = (p1[m] - p1[i2]) - t2 * (p0[m] - p0[i2])
            s11 = ((p2[m] - p2[i1]) - 2 * t1 * (p1[m] - p1[i1])
                   + t1 * t1 * (p0[m] - p0[i1]))
            s22 = ((p2[m] - p2[i2]) - 2 * t2 * (p1[m] - p1[i2])
                   + t2 * t2 * (p0[m] - p0[i2]))
            s12 = ((p2[m] - p2[i2]) - (t1 + t2) * (p1[m] - p1[i2])
                   + t1 * t2 * (p0[m] - p0[i2]))
            sz = q0[m]
            s1z = (q1[m] - q1[i1]) - t1 * (q0[m] - q0[i1])
            s2z = (q1[m] - q1[i2]) - t2 * (q0[m] - q0[i2])
            det = (sw * (s11 * s22 - s12 * s12)
                   - su1 * (su1 * s22 - s12 * su2)
                   + su2 * (su1 * s12 - s11 * su2))
            if abs(det) < 1e-9:
                continue
            ca = (sz * (s11 * s22 - s12 * s12)
                  - su1 * (s1z * s22 - s12 * s2z)
                  + su2 * (s1z * s12 - s11 * s2z)) / det
            cb = (sw * (s1z * s22 - s12 * s2z)
                  - sz * (su1 * s22 - s12 * su2)
                  + su2 * (su1 * s2z - s1z * su2)) / det
            cc = (sw * (s11 * s2z - s1z * s12)
                  - su1 * (su1 * s2z - s1z * su2)
                  + sz * (su1 * s12 - s11 * su2)) / det
            sse = r2[m] - (ca * sz + cb * s1z + cc * s2z)
            if best is None or sse < best[0]:
                best = (max(sse, 0.0), t1, t2, ca, cb, cc)
    return best


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for name in sorted(os.listdir(ind)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(ind, name), encoding="utf-8") as f:
            d = json.loads(f.read())
        lab, onset = classify(d["timestamps"], d["values"])
        with open(os.path.join(outd, name[:-3] + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"label": lab, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
