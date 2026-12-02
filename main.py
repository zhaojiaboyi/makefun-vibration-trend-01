import bisect
import json
import math
import os
import statistics as st


def med(xs):
    return st.median(xs)


def wmed(pairs):
    pairs = sorted(pairs)
    tot = sum(w for _, w in pairs)
    if tot <= 0:
        return pairs[len(pairs) // 2][0] if pairs else 0.0
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= tot / 2:
            return v
    return pairs[-1][0]


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return 0.0
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def wlinreg(xs, ys, ws, idx):
    # weighted linear regression over idx; returns (slope, slope_se)
    sw = sum(ws[j] for j in idx)
    if sw <= 0 or len(idx) < 3:
        return 0.0, 1e9
    mx = sum(xs[j] * ws[j] for j in idx) / sw
    my = sum(ys[j] * ws[j] for j in idx) / sw
    den = sum(ws[j] * (xs[j] - mx) ** 2 for j in idx)
    if den <= 0:
        return 0.0, 1e9
    slope = sum(ws[j] * (xs[j] - mx) * (ys[j] - my) for j in idx) / den
    sse = sum(ws[j] * (ys[j] - my - slope * (xs[j] - mx)) ** 2 for j in idx)
    var = sse / max(sw - 2, 1.0)
    return slope, math.sqrt(var / den)


def solve(t, v):
    n = len(t)
    if n < 4 or len(v) != n:
        return "insufficient_data", None
    x = [math.log10(max(float(vi), 1e-300)) for vi in v]
    t = [float(ti) for ti in t]

    # ---- floor / inactive detection: largest log-gap split ----
    order = sorted(range(n), key=lambda i: x[i])
    sx = [x[i] for i in order]
    gi, gmax = -1, 0.0
    for j in range(n - 1):
        g = sx[j + 1] - sx[j]
        if g > gmax:
            gmax, gi = g, j
    floor = [False] * n
    if gi >= 0 and gmax >= 0.15:
        lower = order[: gi + 1]
        upper = order[gi + 1 :]
        tight = (sx[gi] - sx[0]) <= 1.5 * gmax + 0.1
        if tight and len(lower) >= 1 and len(upper) >= 4:
            up_med = med([x[i] for i in upper])
            lo_med = med([x[i] for i in lower])
            if up_med - sx[gi] >= 0.25:
                lo_t = [t[i] for i in lower]
                up_t = [t[i] for i in upper]
                separated = max(lo_t) < min(up_t) or max(up_t) < min(lo_t)
                ratio = up_med - lo_med
                is_floor = True
                if separated and ratio < 1.0:
                    lo_span = max(lo_t) - min(lo_t)
                    up_span = max(up_t) - min(up_t)
                    lo_d = len(lower) / lo_span if lo_span > 0 else 1e9
                    up_d = len(upper) / up_span if up_span > 0 else 1e9
                    if not (ratio >= 0.7 and lo_d * 5 < up_d):
                        is_floor = False
                if is_floor:
                    for i in lower:
                        floor[i] = True
                    # a lone upper point between floor neighbours, well below
                    # the active level, is a glitch on a floor reading
                    for i in upper:
                        if 0 < i < n - 1 and floor[i - 1] and floor[i + 1] and x[i] < up_med - 0.2:
                            floor[i] = True

    # isolated floor points between active neighbours count as glitches (active)
    glitch = [False] * n
    for i in range(n):
        if floor[i] and 0 < i < n - 1 and not floor[i - 1] and not floor[i + 1]:
            floor[i] = False
            glitch[i] = True

    # ---- glitch detection among active points ----
    act_idx = [i for i in range(n) if not floor[i]]
    for pos, i in enumerate(act_idx):
        if glitch[i]:
            continue
        left = [x[act_idx[k]] for k in range(max(0, pos - 3), pos)]
        right = [x[act_idx[k]] for k in range(pos + 1, min(len(act_idx), pos + 4))]
        if left and right:
            lm, rm = med(left), med(right)
            if abs(lm - rm) < 0.25 and abs(x[i] - lm) > 0.4 and abs(x[i] - rm) > 0.4:
                glitch[i] = True

    # ---- rules A and B ----
    act_t = [t[i] for i in act_idx]
    if len(act_t) < 15:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < 14:
        return "insufficient_data", None

    pts = [(t[i], x[i]) for i in act_idx if not glitch[i]]
    if len(pts) < 8:
        return "insufficient_data", None
    pt = [p[0] for p in pts]
    px = [p[1] for p in pts]
    m = len(pts)
    span = pt[-1] - pt[0]

    # ---- binning ----
    width = max(1.0, span / 40.0)
    bins = {}
    for tt, xx in pts:
        bins.setdefault(int((tt - pt[0]) / width), []).append((tt, xx))
    keys = sorted(bins)
    bc, bm, bw = [], [], []
    for k in keys:
        items = bins[k]
        bc.append(med([a for a, _ in items]))
        bm.append(med([b for _, b in items]))
        bw.append(len(items))
    nb = len(bc)

    # noise scale from residuals vs a rolling median (robust to trend)
    resid = []
    for j in range(m):
        neigh = [px[k] for k in range(max(0, j - 2), min(m, j + 3)) if k != j]
        if neigh:
            resid.append(px[j] - med(neigh))
    if resid:
        med_r = med(resid)
        sigma = 1.4826 * med([abs(r - med_r) for r in resid])
    else:
        sigma = 0.05
    sigma = max(sigma, 0.01)

    e_cut = pt[0] + 0.3 * span
    l_cut = pt[-1] - 0.3 * span
    e_pairs = [(bm[j], bw[j]) for j in range(nb) if bc[j] <= e_cut]
    l_pairs = [(bm[j], bw[j]) for j in range(nb) if bc[j] >= l_cut]
    if not e_pairs or not l_pairs:
        return "no_change", None
    E = wmed(e_pairs)
    L = wmed(l_pairs)
    nE = sum(w for _, w in e_pairs)
    nL = sum(w for _, w in l_pairs)
    theta = max(0.075, 3.0 * sigma / math.sqrt(min(nE, nL)))
    M = max(bm)

    def first_crossing(thresh, base, t_min=None, t_max=None):
        for j in range(m):
            if t_min is not None and pt[j] < t_min:
                continue
            if t_max is not None and pt[j] > t_max:
                break
            if px[j] > thresh:
                nxt = px[j + 1 : j + 4]
                if not nxt or sum(1 for y in nxt if y > base) >= min(2, len(nxt)):
                    return pt[0] if j == 0 else (pt[j - 1] + pt[j]) / 2.0
        return pt[-1] if t_max is None else None

    def crossing_trend(pre_level, delta_total, t_min=None):
        thr = pre_level + min(max(2.0 * sigma, 0.08 * delta_total), 0.3 * delta_total)
        evals = 0
        for j in range(m):
            if t_min is not None and pt[j] < t_min:
                continue
            if px[j] > thr and med(px[j : j + 4]) > thr:
                evals += 1
                if evals > 300:
                    break
                i5 = bisect.bisect_left(pt, pt[j] + 5)
                i15 = bisect.bisect_left(pt, pt[j] + 15)
                a = px[j:i5]
                b = px[i5:i15]
                if a and b and med(b) - med(a) > 0.5 * sigma:
                    return pt[0] if j == 0 else (pt[j - 1] + pt[j]) / 2.0
        return None

    def changepoint(idxs):
        # best two-mean split over bin indices idxs; (sse, k_pos, mp, mq, wp, wq)
        best = None
        for kk in range(1, len(idxs)):
            pre = idxs[:kk]
            post = idxs[kk:]
            wp = sum(bw[j] for j in pre)
            wq = sum(bw[j] for j in post)
            mp = sum(bm[j] * bw[j] for j in pre) / wp
            mq = sum(bm[j] * bw[j] for j in post) / wq
            sse = sum(bw[j] * (bm[j] - mp) ** 2 for j in pre) + sum(bw[j] * (bm[j] - mq) ** 2 for j in post)
            if best is None or sse < best[0]:
                best = (sse, kk, mp, mq, wp, wq)
        return best

    # ---- rule C: clear upward departure only at the very end ----
    for k in range(2, 6):
        if m - k < 6:
            break
        suffix = pts[m - k :]
        before = pts[: m - k]
        pre_lvl = med([xx for _, xx in before[-15:]])
        svals = [xx for _, xx in suffix]
        if not all(xx > pre_lvl + theta for xx in svals):
            continue
        if before[-1][1] > pre_lvl + theta:
            continue
        if svals[0] - svals[-1] > theta:
            continue
        bidx = [j for j in range(nb) if bc[j] < suffix[0][0]]
        if len(bidx) >= 4:
            # an earlier confirmed change means the before segment ends at a
            # clearly different level than it started (window medians average
            # out operating-level cycling)
            q = max(1, int(round(0.3 * len(bidx))))
            early_lvl = med([bm[j] for j in bidx[:q]])
            late_lvl = med([bm[j] for j in bidx[-q:]])
            if late_lvl - early_lvl >= theta:
                continue  # an earlier change exists; classify that instead
            if max(bm[j] for j in bidx) >= med(svals) - 0.02:
                continue  # return to an earlier high regime
        last_pre = max([tt for tt in act_t if tt < suffix[0][0]], default=act_t[0])
        if act_t[-1] - (last_pre + suffix[0][0]) / 2.0 < 7:
            return "insufficient_data", None

    label, onset = "no_change", None

    # ---- spike check: middle elevation that mostly recovered ----
    # peak estimate from rolling 3-point medians (bin medians dilute brief peaks)
    Mp = max(med(px[j : j + 3]) for j in range(m - 2)) if m >= 3 else M
    if Mp - max(E, L) >= max(0.12, theta) and (Mp - L) >= 0.5 * (Mp - E):
        B0 = (E + L) / 2.0
        hi = [(tt, xx) for tt, xx in pts if xx > B0 + 0.5 * (Mp - B0)]
        if len(hi) >= 3 and hi[-1][0] - hi[0][0] >= 2:
            # recurring near-peak episodes (by bin medians) are operating
            # levels, not a spike; lesser excursions are wander/noise
            hi_bins = [bc[j] for j in range(nb) if bm[j] > B0 + 0.75 * (Mp - B0)]
            episodes = 0
            prev = None
            for tt in hi_bins:
                if prev is None or tt - prev > 10:
                    episodes += 1
                prev = tt
            after = [xx for tt, xx in pts if tt > hi[-1][0]]
            if episodes <= 1 and after and med(after) <= E + 0.55 * (Mp - E):
                label = "spike_recovery"
                onset = first_crossing(B0 + 0.3 * (Mp - B0), B0, t_min=hi[0][0] - 20)

    if label == "no_change":
        # ---- changepoint change (step or rise) ----
        cp = changepoint(list(range(nb)))
        if cp is not None:
            _, kk, mp, mq, wp, wq = cp
            k = kk
            delta_cp = mq - mp
            gate = max(0.06, 2.5 * sigma * math.sqrt(1.0 / wp + 1.0 / wq))
            if delta_cp >= gate:
                t_k = bc[k]
                pre_pts = [xx for tt, xx in pts if t_k - max(45.0, 2 * width) <= tt < t_k - max(12.0, width)]
                if len(pre_pts) < 4:
                    pre_pts = [xx for tt, xx in pts if t_k - 30 <= tt < t_k]
                post_pts = [xx for tt, xx in pts if t_k <= tt < t_k + max(30.0, width)]
                pre_level = med(pre_pts) if len(pre_pts) >= 4 else mp
                post_level = med(post_pts) if len(post_pts) >= 4 else mq
                delta_loc = post_level - pre_level
                if delta_loc < 0.5 * delta_cp:
                    # local windows missed the transition (wide bins); trust
                    # the changepoint segment means instead
                    pre_level, post_level = mp, mq
                    delta_loc = post_level - pre_level
                delta_test = max(delta_loc, L - pre_level)
                if delta_test >= theta and delta_loc > 0:
                    t_min = t_k - 0.35 * span
                    onset_step = first_crossing(
                        pre_level + 0.4 * delta_loc,
                        pre_level + 0.2 * delta_loc,
                        t_min=t_k - 0.15 * span,
                        t_max=t_k + 0.15 * span,
                    )
                    if onset_step is None:
                        onset_step = t_k
                    idx_all = [j for j in range(nb) if bc[j] >= onset_step]
                    # rise vs step: does the level keep rising well after the
                    # initial transition? Compare an early post window (after
                    # any ramp) with the final window; slope test as backup.
                    is_rise = False
                    if len(idx_all) >= 4:
                        post_span = bc[idx_all[-1]] - onset_step
                        early = [bm[j] for j in idx_all if onset_step + 0.15 * post_span <= bc[j] <= onset_step + 0.4 * post_span]
                        late = [bm[j] for j in idx_all if bc[j] >= bc[idx_all[-1]] - 0.2 * post_span]
                        level_diff = (med(late) - med(early)) if early and late else 0.0
                        thr_rise = max(0.08 * delta_test, 0.6 * theta)
                        cut = onset_step + 0.6 * post_span
                        idx = [j for j in idx_all if bc[j] >= cut]
                        slope_ok = False
                        if len(idx) >= 3:
                            slope, se = wlinreg(bc, bm, bw, idx)
                            last_rise = slope * (bc[idx[-1]] - bc[idx[0]])
                            slope_ok = slope > 2 * se and last_rise >= max(0.05 * delta_test, 0.02)
                        is_rise = level_diff >= thr_rise or (level_diff >= 0.5 * thr_rise and slope_ok)
                    if is_rise:
                        label = "sustained_rise"
                        onset = crossing_trend(pre_level, delta_test, t_min=t_min)
                        if onset is None and len(idx_all) >= 3:
                            # back-extrapolate the early post-onset trend to the
                            # pre level (crossing search found nothing usable)
                            n60 = max(3, int(round(0.6 * len(idx_all))))
                            sub = idx_all[:n60]
                            slope, _se = wlinreg(bc, bm, bw, sub)
                            if slope > 0:
                                sw = sum(bw[j] for j in sub)
                                mt = sum(bc[j] * bw[j] for j in sub) / sw
                                mv = sum(bm[j] * bw[j] for j in sub) / sw
                                t_cross = mt + (pre_level + 0.05 * delta_test - mv) / slope
                                onset = min(max(t_cross, t_k - 0.45 * span), onset_step)
                        if onset is None:
                            onset = onset_step
                        end_level = L
                    else:
                        label = "step_stable"
                        onset = onset_step
                        end_level = post_level
                    # regime-return guard: the end level was already held as a
                    # sustained regime before onset (operating level return).
                    # Isolated elevated bins (restart transients) do not count.
                    pre_bins = [(bc[j], bm[j]) for j in range(nb) if bc[j] < onset]
                    run = 0
                    max_run = 0
                    for tt, vv in pre_bins:
                        if vv >= end_level - 0.4 * theta:
                            run += 1
                            max_run = max(max_run, run)
                        else:
                            run = 0
                    if max_run >= 3:
                        label, onset = "no_change", None
        if label == "no_change":
            # slow-rise fallback: overall linear trend on bins
            slope, se = wlinreg(bc, bm, bw, list(range(nb)))
            if slope > 0 and slope * span >= theta and slope > 2 * se:
                onset = crossing_trend(E, slope * span) or first_crossing(E + max(2 * sigma, 0.08 * slope * span), E)
                label = "sustained_rise"

    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        pre_act = [tt for tt in act_t if tt < onset]
        post_act = [tt for tt in act_t if tt >= onset]
        if len(pre_act) < 6 or (pre_act and pre_act[-1] - pre_act[0] < 10):
            return "no_change", None
        if len(post_act) <= 1:
            return "no_change", None
        onset = min(max(onset, t[0]), t[-1])
        return label, round(float(onset), 4)

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8") as f:
                data = json.load(f)
            label, onset = solve(data["timestamps"], data["values"])
        except Exception:
            label, onset = "no_change", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
