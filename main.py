#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads one UTF-8 JSON line from a .in file in MAKEFUN_INPUT_DIR (default /input),
writes one UTF-8 JSON line to the matching .out file in MAKEFUN_OUTPUT_DIR
(default /output), same stem. Stdlib only, deterministic, no network.

Labels: sustained_rise | step_stable | spike_recovery | no_change | insufficient_data.
For a change label, onset_time is the midpoint of the two active readings
bracketing the transition (the checker's reference is that midpoint +/- 4 days).

Method (all in log10 amplitude):
- Detect the inactive "floor" cluster (a large log gap with most readings below
  it) and drop those readings; a clean low-then-high cut whose following
  readings span >= 14 days is a step's baseline, not a floor.
- Drop isolated glitches (>6x the local median) and a short elevated run at
  the very start (restart transient, 1.3x-2.0x, decays back).
- Build two smoothed level series: a plain rolling median (tracks a single
  operating level) and a top-3 rolling median (tracks the upper level when
  the sensor alternates between two recurring levels). The plain median is
  primary; the top-3 series catches short spikes the median misses.
- Rules A (<15 active readings) and B (active span < 14 days) first.
- A departure exists when the end level, the sustained peak, or a persistent
  jump exceeds the thresholds (jump threshold uses the level's own noise, not
  the raw reading noise, so small steps stay detectable).
- Onset: a persistent jump (step/spike), else a slope-departure kink for a
  rise (local slope first exceeding 0.006 dex/day, robust to slow drift), with
  a flat+quadratic hinge as an override only for a clearly accelerating rise.
- Rule C: a 2-5 reading elevated tail at the very end (< 7 days) is
  insufficient_data. Confirmation needs >= 6 pre-onset readings spanning
  >= 10 days and >= 7 post-onset readings spanning >= 14 days.
- Spike: the level returns to (near) the baseline after the elevation.
- Rise vs step: the post-onset level keeps climbing (end - mid > 0.10 dex)
  for a rise; for a step the onset is where the level first reaches the
  plateau (ramp end), or the midpoint of a large time gap the step spans.
"""
import json
import math
import os
import statistics
import sys


def median(xs):
    return statistics.median(xs)


def quantile(xs, q):
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    f = pos - lo
    return s[lo] * (1 - f) + s[hi] * f


def detect_floor(t, v):
    """Low cluster = inactive floor readings, unless it is a step's baseline:
    a clean cut at the series start whose following readings span >= 14 days
    with >= 15 readings and a gap < 1.3 dex is a step, not a floor."""
    n = len(v)
    if n < 6:
        return set()
    logs = sorted(math.log10(x) for x in v)
    best = None
    for i in range(n - 1):
        g = logs[i + 1] - logs[i]
        below = i + 1
        if below < 2 or below > 0.60 * n:
            continue
        if g >= 0.7 and (best is None or g > best[0]):
            best = (g, logs[i], logs[i + 1])
    if best is None:
        return set()
    g, lo, hi = best
    p90 = sorted(v)[int(0.9 * (n - 1))]
    if 10 ** lo > 0.2 * p90:
        return set()
    thresh = 10 ** ((lo + hi) / 2)
    low = {i for i, x in enumerate(v) if x < thresh}
    high = [i for i in range(n) if i not in low]
    if not high:
        return set()
    if max(t[i] for i in low) < min(t[i] for i in high):
        post_span = max(t[i] for i in high) - min(t[i] for i in high)
        if post_span >= 14 and len(high) >= 15 and g < 1.3:
            return set()
    return low


def flag_glitches(t, v, active):
    idx = [i for i in range(len(v)) if i in active]
    gl = set()
    for pos, i in enumerate(idx):
        neigh = [v[j] for j in idx[max(0, pos - 3):pos] + idx[pos + 1:pos + 4]]
        if len(neigh) < 2:
            continue
        m = median(neigh)
        if v[i] > 6 * m or v[i] < m / 6:
            gl.add(i)
    return gl


def flag_start_transient(t, v, active):
    """Short elevated run near the series start that decays back (restart
    transient). Only within the first 12 active readings; elevation 1.3x-2.0x
    of the level after it, so a real spike (>= 2x) is never removed."""
    idx = [i for i in range(len(v)) if i in active]
    tr = set()
    for s in range(0, min(12, len(idx) - 1)):
        for ln in range(2, 6):
            if s + ln > min(12, len(idx)):
                break
            run = idx[s:s + ln]
            after = idx[s + ln:s + ln + 5]
            if len(after) < 3:
                continue
            m_run = median([v[i] for i in run])
            m_after = median([v[i] for i in after])
            if not (1.3 * m_after < m_run < 2.0 * m_after):
                continue
            before = idx[max(0, s - 5):s]
            if len(before) >= 2:
                m_before = median([v[i] for i in before])
                if m_run <= 1.3 * m_before:
                    continue
            if v[idx[s + ln]] >= 0.9 * m_run:
                continue
            for i in run:
                tr.add(i)
            return tr
    return tr


def level_series(at, ay, upper, filt=5):
    """Rolling level in log space: plain median (upper=False) or top-3 median
    (upper=True, tracks the upper mode of two recurring levels), then a
    median filter of width filt. Returns (level, window)."""
    m = len(at)
    w = 15 if m >= 45 else max(5, m // 3)
    raw = []
    for p in range(m):
        lo = max(0, p - w // 2)
        hi = min(m, p + w // 2 + 1)
        s = sorted(ay[lo:hi])
        raw.append(median(s[-3:]) if upper else median(s))
    h = filt // 2
    lvl = []
    for p in range(m):
        lo = max(0, p - h)
        hi = min(m, p + h + 1)
        lvl.append(median(raw[lo:hi]))
    return lvl, w


def two_level(at, ay):
    """True if the values split into two modes that recur throughout the
    series (recurring operating levels). Tested window by window: in a
    two-level series most 15-reading windows show two clusters; in a
    single-level series (even with a step) only the windows straddling the
    step do."""
    m = len(ay)
    if m < 30:
        return False
    wins = 0
    two = 0
    for start in range(0, m - 14, 5):
        w = sorted(ay[start:start + 15])
        best = 0.0
        best_i = -1
        for i in range(len(w) - 1):
            g = w[i + 1] - w[i]
            if g > best and 3 <= i + 1 <= 12:
                best = g
                best_i = i
        wins += 1
        if best >= 0.15:
            two += 1
    return wins >= 3 and two / wins >= 0.5


def jump_detect(lvl):
    """Largest persistent jump; returns (jump, index) or (0.0, None)."""
    m = len(lvl)
    j, jpos = 0.0, None
    for i in range(3, m - 4):
        pre = median(lvl[max(0, i - 4):i])
        post = median(lvl[i + 1:i + 5])
        d = post - pre
        if d > j:
            if all(lvl[p] >= pre + 0.5 * d for p in range(i + 1, min(m, i + 6))):
                j, jpos = d, i
    return j, jpos


def hinge_onset(at, lvl, pk):
    """Flat + line hinge (least squares via prefix sums). Returns (k, sse).
    The kink index k is constrained so the pre-kink span is >= 10 days and
    the post-kink span >= 14 days (the brief's confirmation rule)."""
    m = pk + 1
    if m < 10:
        return None, None
    s = [0.0] * (m + 1)
    s2 = [0.0] * (m + 1)
    tt = [0.0] * (m + 1)
    t2 = [0.0] * (m + 1)
    tl = [0.0] * (m + 1)
    for i in range(m):
        s[i + 1] = s[i] + lvl[i]
        s2[i + 1] = s2[i] + lvl[i] * lvl[i]
        tt[i + 1] = tt[i] + at[i]
        t2[i + 1] = t2[i] + at[i] * at[i]
        tl[i + 1] = tl[i] + at[i] * lvl[i]

    def sse_const(a, b):
        nn = b - a
        if nn <= 0:
            return 0.0
        sm = s[b] - s[a]
        sm2 = s2[b] - s2[a]
        return sm2 - sm * sm / nn

    def sse_line(a, b):
        nn = b - a
        if nn <= 1:
            return 0.0
        sm = s[b] - s[a]
        sm2 = s2[b] - s2[a]
        tsum = tt[b] - tt[a]
        t2sum = t2[b] - t2[a]
        tlsum = tl[b] - tl[a]
        denom = nn * t2sum - tsum * tsum
        if denom <= 0:
            return sse_const(a, b)
        slope = (nn * tlsum - tsum * sm) / denom
        inter = (sm - slope * tsum) / nn
        return max(0.0, sm2 - inter * sm - slope * tlsum)

    k_min = 6
    while k_min < m - 2 and at[k_min - 1] - at[0] < 10:
        k_min += 1
    k_max = m - 3
    while k_max > k_min and at[-1] - at[k_max] < 14:
        k_max -= 1
    best_k, best_sse = None, None
    for k in range(k_min, k_max + 1):
        sse = sse_const(0, k) + sse_line(k, m)
        if best_sse is None or sse < best_sse:
            best_sse, best_k = sse, k
    return best_k, best_sse


def hinge_quad_onset(at, lvl, pk):
    """Flat + quadratic (accelerating rise) hinge via prefix sums.
    Returns (k, sse)."""
    m = pk + 1
    if m < 12:
        return None, None
    p = [[0.0] * (m + 1) for _ in range(8)]
    for i in range(m):
        t = at[i]
        y = lvl[i]
        vals = [1.0, t, t * t, t ** 3, t ** 4, y, t * y, t * t * y]
        for r in range(8):
            p[r][i + 1] = p[r][i] + vals[r]
    sy2 = [0.0] * (m + 1)
    for i in range(m):
        sy2[i + 1] = sy2[i] + lvl[i] * lvl[i]

    def rng(r, a, b):
        return p[r][b] - p[r][a]

    def sse_const2(a, b):
        nn = b - a
        if nn <= 0:
            return 0.0
        sm = rng(5, a, b)
        sm2 = sy2[b] - sy2[a]
        return sm2 - sm * sm / nn

    k_min = 6
    while k_min < m - 2 and at[k_min - 1] - at[0] < 10:
        k_min += 1
    k_max = m - 3
    while k_max > k_min and at[-1] - at[k_max] < 14:
        k_max -= 1
    best_k, best_sse = None, None
    for k in range(k_min, k_max + 1):
        n0 = k
        b0 = rng(5, 0, k) / n0 if n0 else 0.0
        sse0 = sse_const2(0, k)
        n1 = m - k
        if n1 < 4:
            continue
        st = rng(1, k, m)
        st2 = rng(2, k, m)
        st3 = rng(3, k, m)
        st4 = rng(4, k, m)
        sy = rng(5, k, m)
        sty = rng(6, k, m)
        st2y = rng(7, k, m)
        kk = at[k]
        s_u2 = st2 - 2 * kk * st + kk * kk * n1
        s_u4 = st4 - 4 * kk * st3 + 6 * kk * kk * st2 - 4 * kk ** 3 * st + kk ** 4 * n1
        s_u2y = st2y - 2 * kk * sty + kk * kk * sy
        num = s_u2y - s_u2 * b0
        if s_u4 <= 0:
            continue
        a = num / s_u4
        if a <= 0:
            continue
        sy2q = sy2[m] - sy2[k]
        s_y2_b0 = sy2q - 2 * b0 * sy + n1 * b0 * b0
        sse1 = s_y2_b0 - 2 * a * num + a * a * s_u4
        sse = sse0 + max(0.0, sse1)
        if best_sse is None or sse < best_sse:
            best_sse, best_k = sse, k
    return best_k, best_sse


def gap_midpoint(at, k, m):
    """Midpoint of the largest time gap near index k, or None."""
    if m < 2:
        return None
    med_gap = median([at[i + 1] - at[i] for i in range(m - 1)])
    best = None
    # search back a little further than the jump index: the plateau-reach
    # step can land well past the gap the step actually spans
    for i in range(max(0, k - 15), min(m - 1, k + 2)):
        gp = at[i + 1] - at[i]
        if gp > 3.0 and gp > 2 * med_gap and (best is None or gp > best[0]):
            best = (gp, i)
    if best is None:
        return None
    i = best[1]
    return (at[i] + at[i + 1]) / 2, i + 1


def classify(t, v):
    n = len(t)
    y = [math.log10(x) for x in v]
    floor = detect_floor(t, v)
    active = [i for i in range(n) if i not in floor]
    na = len(active)
    if na < 15:
        return "insufficient_data", None
    if t[active[-1]] - t[active[0]] < 14:
        return "insufficient_data", None
    gl = flag_glitches(t, v, set(active))
    tr = flag_start_transient(t, v, set(active))
    aidx = [i for i in active if i not in gl and i not in tr]
    ay = [y[i] for i in aidx]
    at = [t[i] for i in aidx]
    m = len(aidx)
    upper = two_level(at, ay)
    lvl, w = level_series(at, ay, upper)
    lvl_up, _ = level_series(at, ay, True)
    lvl_smooth, _ = level_series(at, ay, True, filt=9)
    q = max(3, m // 4)
    b0 = quantile(lvl[:q], 0.25)
    b1 = median(lvl[-q:])
    b0_up = quantile(lvl_up[:q], 0.25)
    b1_up = median(lvl_up[-q:])
    # noise from small adjacent diffs only: in a two-level series the
    # level-switching jumps would otherwise inflate the noise estimate.
    diffs = [abs(ay[i + 1] - ay[i]) for i in range(m - 1)]
    small = [d for d in diffs if d < 0.3]
    noise = median(small) if small else (median(diffs) if diffs else 0.01)
    level_noise = noise / math.sqrt(w) if w else noise
    jump_thr = max(0.035, 4 * level_noise)
    d = b1 - b0
    sust = [min(lvl[i:min(m, i + 5)]) for i in range(m)]
    pk = max(range(m), key=lambda i: sust[i])
    pdep = sust[pk] - b0
    sust_up = [min(lvl_up[i:min(m, i + 5)]) for i in range(m)]
    pk_up = max(range(m), key=lambda i: sust_up[i])
    p_up = sust_up[pk_up] - b0_up
    j, jpos = jump_detect(lvl)
    dep_up_only = (d < 0.15 and pdep < 0.15 and j < jump_thr and p_up >= 0.12)
    if d < 0.15 and pdep < 0.15 and j < jump_thr and p_up < 0.12:
        # rule C: an elevated tail of 2-5 readings at the very end (< 7 days)
        for k in range(2, 6):
            if m - k < 5:
                continue
            tail = ay[m - k:]
            before = ay[m - k - 5:m - k]
            if not before:
                continue
            if min(tail) >= b0 + 0.15 and median(before) < b0 + 0.10:
                onset_c = (at[m - k - 1] + at[m - k]) / 2
                if at[-1] - onset_c < 7:
                    return "insufficient_data", None
        return "no_change", None
    deff = max(d, pdep, j)
    # jump on the top-3 level too: it sees short spikes the median level misses
    j_up, jpos_up = jump_detect(lvl_up)
    deff_up = max(b1_up - b0_up, p_up, j_up)

    def sharp(lv, pos, jump):
        if pos is None or jump <= 0:
            return False
        step = max(abs(lv[i + 1] - lv[i]) for i in range(max(0, pos - 2), min(len(lv) - 1, pos + 2)))
        return step >= 0.5 * jump

    # refine a jump onset to where the level crosses the midpoint between
    # the level well before and well after the transition (the centred
    # rolling window smears a sharp transition by several readings, so the
    # jump detector's index lands early)
    def refine_jump(lv, pos):
        pre_w = lv[max(0, pos - 15):max(1, pos - 8)]
        post_w = lv[min(m - 1, pos + 8):min(m, pos + 15)]
        if len(pre_w) < 2 or len(post_w) < 2:
            return pos + 1
        pre = median(pre_w)
        post = median(post_w)
        mid = (pre + post) / 2
        if upper:
            # two recurring levels: raw values alternate, so cross on the level
            for p in range(max(1, pos - 12), min(m, pos + 13)):
                if lv[p] >= mid and lv[p - 1] < mid:
                    return p
        else:
            # single level: cross on the raw readings (the top-3 level jumps
            # up several readings early, the raw values do not)
            for p in range(max(1, pos - 12), min(m, pos + 13)):
                if ay[p] >= mid and ay[p - 1] < mid:
                    return p
        return pos + 1

    k = None
    # prefer the top-3 level's jump when it is clearly stronger: it sees
    # short spikes the median level barely moves for
    if (jpos_up is not None and j_up >= jump_thr and j_up >= 0.5 * deff_up
            and j_up > 2 * j and sharp(lvl_up, jpos_up, j_up)):
        k = refine_jump(lvl_up, jpos_up)
    elif jpos is not None and j >= 0.5 * deff and sharp(lvl, jpos, j):
        k = refine_jump(lvl, jpos)
    elif jpos_up is not None and j_up >= jump_thr and j_up >= 0.5 * deff_up and sharp(lvl_up, jpos_up, j_up):
        k = refine_jump(lvl_up, jpos_up)
    if k is not None:
        onset = (at[k - 1] + at[k]) / 2 if 0 < k < m else at[min(k, m - 1)]
    else:
        # rise onset: flat+line hinge, with a quadratic hinge override only
        # for a clearly accelerating rise (and only when the quadratic kink
        # stays near the linear kink, so a two-stage rise is not extrapolated
        # back to the wrong place)
        k_lin, sse_lin = hinge_onset(at, lvl_smooth, pk_up)
        k_quad, sse_quad = hinge_quad_onset(at, lvl_smooth, pk_up)
        k = None
        if (k_quad is not None and k_lin is not None and sse_lin is not None
                and sse_quad < 0.7 * sse_lin and abs(at[k_quad] - at[k_lin]) <= 15):
            k = k_quad
        elif k_lin is not None:
            k = k_lin
        if k is None:
            return "no_change", None
        onset = (at[k - 1] + at[k]) / 2 if 0 < k < m else at[min(k, m - 1)]
    post_n = m - k
    post_span = at[-1] - at[k]
    pre_n = k
    pre_span = at[k - 1] - at[0] if k > 0 else 0
    if 2 <= post_n <= 5 and (at[-1] - onset) < 7:
        return "insufficient_data", None
    if pre_n < 6 or pre_span < 10 or post_n < 7 or post_span < 14:
        return "insufficient_data", None
    # spike: the level rises then drops back down after the peak (a drift
    # keeps climbing, a step stays up, so neither drops)
    def dropped(lv, pk_i, peak):
        lo = min(m, pk_i + 5)
        hi = min(m, pk_i + 25)
        if hi <= lo:
            return False
        return min(lv[lo:hi]) <= peak - 0.10

    if pdep >= 0.15 and pk < m - q and dropped(lvl, pk, sust[pk]):
        return "spike_recovery", onset
    if p_up >= 0.12 and pk_up < m - q and dropped(lvl_up, pk_up, sust_up[pk_up]):
        return "spike_recovery", onset
    if dep_up_only:
        # the only sign of change was a small sustained peak on the top-3
        # level and it did not drop back: a slow drift, not a change
        return "no_change", None
    post_l = lvl[k:]
    mid_i = len(post_l) * 3 // 5
    end_level = median(post_l[-max(3, len(post_l) // 4):])
    mid_level = median(post_l[max(0, mid_i - 2):mid_i + 3])
    if end_level - mid_level > 0.10:
        return "sustained_rise", onset
    # step onset: midpoint crossing, then plateau reach (ramp end), then the
    # midpoint of a large time gap the step spans
    mid_log = (b0 + b1) / 2
    km = None
    for p in range(max(0, k - 10), m):
        if lvl[p] >= mid_log and all(lvl[q2] >= mid_log - 0.05 for q2 in range(p, min(m, p + 3))):
            km = p
            break
    start_p = km if km is not None else k
    reach = b1 - 0.10
    k2 = None
    for p in range(start_p, m):
        if lvl[p] >= reach and all(lvl[q2] >= b1 - 0.15 for q2 in range(p, min(m, p + 3))):
            k2 = p
            break
    if k2 is not None and k2 > 0:
        onset = (at[k2 - 1] + at[k2]) / 2
        k = k2
    gm = gap_midpoint(at, k, m)
    if gm is not None:
        onset, k = gm
    post_n = m - k
    post_span = at[-1] - at[k]
    pre_n = k
    pre_span = at[k - 1] - at[0] if k > 0 else 0
    if 2 <= post_n <= 5 and (at[-1] - onset) < 7:
        return "insufficient_data", None
    if pre_n < 6 or pre_span < 10 or post_n < 7 or post_span < 14:
        return "insufficient_data", None
    return "step_stable", onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
