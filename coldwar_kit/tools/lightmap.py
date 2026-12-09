"""Lightmap UVs (TEXCOORD_1) in pure numpy: no xatlas.

unwrap(P, I) -> (uv1 per triangle corner (m,3,2), chart id per triangle, info)

Method
  1. weld positions, find edge-adjacent triangles
  2. classify every triangle by the nearest of the six axis directions (normal cones <= 54.7 deg),
     split classes into edge-connected charts -> a flat face (with half of its bevels) is ONE chart
  3. flatten each chart by planar projection on its area-weighted mean normal
  4. reject charts that fold (back-facing in projection) or self-overlap (rasterised), split them by
     depth along the normal and re-connect, repeat
  5. rotate each chart to its smallest bounding rectangle, scale ALL charts by one factor
     (uniform texel density in the asset) and skyline-pack them on a 256-cell grid with a gutter,
     binary searching the largest scale that fits inside 0..1.
Gutter: GAP cells of 1/256 between charts (default 4 = 2 texels at 128 px, 1 at 64, 4 at 256)
and BORDER cells to the atlas edge. Charts start on the cell grid (texel aligned at 256/128/64).
"""
import math
import numpy as np

GRID = 256
GAP = 4
BORDER = 2
AXES = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float)
JIT = (0.5 + 0.01371, 0.5 + 0.02913)   # sample offset inside a pixel (avoids exact edge hits)


# ------------------------------------------------------------------ helpers
def components(n, a, b):
    """Connected components of n items joined by pairs (a[i], b[i]). Returns compact labels."""
    parent = np.arange(n)
    if len(a):
        for _ in range(200):
            pa, pb = parent[a], parent[b]
            diff = pa != pb
            if not diff.any(): break
            lo = np.minimum(pa[diff], pb[diff]); hi = np.maximum(pa[diff], pb[diff])
            np.minimum.at(parent, hi, lo)
            while True:
                pp = parent[parent]
                if (pp == parent).all(): break
                parent = pp
    _, lab = np.unique(parent, return_inverse=True)
    return lab.reshape(-1)


def tri_adjacency(P, I, eps=1e-5):
    """Pairs of triangles sharing an edge (positions welded at eps)."""
    key = np.round(P / eps).astype(np.int64)
    _, w = np.unique(key, axis=0, return_inverse=True); w = w.reshape(-1)
    W = w[I]
    e = np.stack([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]], 1).reshape(-1, 2)
    e.sort(1)
    t = np.repeat(np.arange(len(I)), 3)
    ok = e[:, 0] != e[:, 1]
    e, t = e[ok], t[ok]
    k = e[:, 0] * (w.max() + 1) + e[:, 1]
    o = np.argsort(k, kind="stable"); k, t = k[o], t[o]
    same = k[1:] == k[:-1]
    a, b = t[:-1][same], t[1:][same]
    ok = a != b
    return a[ok], b[ok], w


def raster_counts(T, R, gid=None, ngroups=1, chunk=4_000_000, samples=False):
    """Count, per pixel of an R x R grid per group, how many triangles strictly contain the pixel
    sample point. T: (m,3,2) in pixel units. Returns (ngroups, R*R) int array
    (and, with samples=True, the (pixel, triangle) pairs of every covered sample)."""
    m = len(T); S_pix, S_tri = [], []
    if gid is None: gid = np.zeros(m, np.int64)
    out = np.zeros(ngroups * R * R, np.int64)
    if m == 0: return (out.reshape(ngroups, R * R), np.zeros(0, np.int64), np.zeros(0, np.int64)) if samples else out.reshape(ngroups, R * R)
    mn = T.min(1); mx = T.max(1)
    x0 = np.clip(np.ceil(mn[:, 0] - JIT[0]), 0, R - 1).astype(np.int64)
    x1 = np.clip(np.floor(mx[:, 0] - JIT[0]), -1, R - 1).astype(np.int64)
    y0 = np.clip(np.ceil(mn[:, 1] - JIT[1]), 0, R - 1).astype(np.int64)
    y1 = np.clip(np.floor(mx[:, 1] - JIT[1]), -1, R - 1).astype(np.int64)
    nx = np.maximum(x1 - x0 + 1, 0); ny = np.maximum(y1 - y0 + 1, 0); cnt = nx * ny
    a = T[:, 0]; b = T[:, 1]; c = T[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    sg = np.sign(area)
    idx = np.nonzero(cnt)[0]
    start = 0
    while start < len(idx):
        cs = np.cumsum(cnt[idx[start:]])
        stop = start + max(1, int(np.searchsorted(cs, chunk)))
        sel = idx[start:stop]; start = stop
        c_ = cnt[sel]; rep = np.repeat(sel, c_)
        off = np.repeat(np.cumsum(c_) - c_, c_)
        k = np.arange(len(rep)) - off
        ix = x0[rep] + k % nx[rep]; iy = y0[rep] + k // nx[rep]
        px = ix + JIT[0]; py = iy + JIT[1]
        s = sg[rep]; inside = s != 0
        for (u, v) in ((a, b), (b, c), (c, a)):
            ux, uy = u[rep, 0], u[rep, 1]; vx, vy = v[rep, 0], v[rep, 1]
            e = ((vx - ux) * (py - uy) - (vy - uy) * (px - ux)) * s
            inside &= e > 0
        pix = gid[rep[inside]] * R * R + iy[inside] * R + ix[inside]
        np.add.at(out, pix, 1)
        if samples: S_pix.append(pix); S_tri.append(rep[inside])
    if samples:
        cat = lambda L: np.concatenate(L) if L else np.zeros(0, np.int64)
        return out.reshape(ngroups, R * R), cat(S_pix), cat(S_tri)
    return out.reshape(ngroups, R * R)


def _basis(n):
    n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)
    ref = np.where(np.abs(n[..., 1:2]) < 0.9, np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    u = np.cross(ref, n); u /= np.linalg.norm(u, axis=-1, keepdims=True) + 1e-12
    v = np.cross(n, u)
    return u, v, n


# ------------------------------------------------------------------ charting
def _project(P, I, chart, nch, fn, area):
    """Per chart mean normal + planar projection. Returns corner coords (m,3,2) and the
    per-triangle dot with the chart normal."""
    acc = np.zeros((nch, 3)); np.add.at(acc, chart, fn * area[:, None])
    L = np.linalg.norm(acc, axis=1)
    bad = L < 1e-12
    if bad.any():  # degenerate chart normal: use the dominant axis of its first triangle
        first = np.full(nch, -1); first[chart[::-1]] = np.arange(len(chart))[::-1]
        acc[bad] = fn[first[bad]]
    u, v, n = _basis(acc)
    C = P[I]  # (m,3,3)
    uc = np.einsum("mkj,mj->mk", C, u[chart]); vc = np.einsum("mkj,mj->mk", C, v[chart])
    dot = np.einsum("mj,mj->m", fn, n[chart])
    depth = np.einsum("mj,mj->m", C.mean(1), n[chart])
    return np.stack([uc, vc], -1), dot, depth


def _overlapping_charts(UV, chart, nch, R=32):
    """Charts whose projected triangles overlap themselves (rasterised at R x R per chart)."""
    mn = np.full((nch, 2), np.inf); mx = np.full((nch, 2), -np.inf)
    flat = UV.reshape(-1, 2); ch3 = np.repeat(chart, 3)
    np.minimum.at(mn, ch3, flat); np.maximum.at(mx, ch3, flat)
    ext = np.maximum((mx - mn).max(1), 1e-9)
    T = (UV - mn[chart][:, None, :]) / ext[chart][:, None, None] * (R - 1e-3)
    # only charts with >1 triangle can overlap
    multi = np.bincount(chart, minlength=nch) > 1
    sel = multi[chart]
    if not sel.any(): return np.zeros(nch, bool)
    cnt = raster_counts(T[sel], R, chart[sel], nch)
    return (cnt > 1).any(1)


def make_charts(P, I, max_rounds=10, single=None):
    t = P[I]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(fn, axis=1) * 0.5
    fn = fn / (2 * area[:, None] + 1e-30)
    cls = np.argmax(fn @ AXES.T, axis=1)
    a, b, _ = tri_adjacency(P, I)
    if single is not None and single.any():  # triangles forced into their own chart (coplanar overlaps)
        ok = ~single[a] & ~single[b]; a, b = a[ok], b[ok]
    keep = cls[a] == cls[b]
    chart = components(len(I), a[keep], b[keep])
    for _ in range(max_rounds):
        nch = chart.max() + 1
        UV, dot, depth = _project(P, I, chart, nch, fn, area)
        bad = np.zeros(nch, bool)
        np.logical_or.at(bad, chart, (dot < 0.15) & (area > 1e-14))
        bad |= _overlapping_charts(UV, chart, nch)
        if not bad.any(): return chart, UV, area
        # split bad charts at the median depth along their normal, then reconnect
        sel = bad[chart]
        med = np.zeros(nch)
        for c in np.nonzero(bad)[0]:
            d = depth[chart == c]; med[c] = 0.5 * (d.min() + d.max())
        side = np.where(sel, depth > med[chart], False)
        # also separate triangles facing away from the chart normal
        side2 = np.where(sel, dot < 0.15, False)
        key = chart * 4 + side * 1 + side2 * 2
        keep = key[a] == key[b]
        chart = components(len(I), a[keep], b[keep])
    # last resort: whatever still overlaps becomes one chart per triangle
    nch = chart.max() + 1
    UV, dot, depth = _project(P, I, chart, nch, fn, area)
    bad = _overlapping_charts(UV, chart, nch) | np.bincount(chart[dot < 0.15], minlength=nch).astype(bool)
    if bad.any():
        sel = bad[chart]
        chart = np.where(sel, chart.max() + 1 + np.arange(len(I)), chart)
        _, chart = np.unique(chart, return_inverse=True)
        UV, dot, depth = _project(P, I, chart, chart.max() + 1, fn, area)
    return chart, UV, area


# ------------------------------------------------------------------ packing
def _orient(UV, chart, nch):
    """Rotate each chart to (approximately) its minimum-area bounding rectangle, wide side along U."""
    flat = UV.reshape(-1, 2); ch3 = np.repeat(chart, 3)
    angs = np.radians(np.arange(0, 90, 3.0))
    ca, sa = np.cos(angs), np.sin(angs)
    xr = flat[:, :1] * ca - flat[:, 1:] * sa  # (3m, A)
    yr = flat[:, :1] * sa + flat[:, 1:] * ca
    A = len(angs)
    def red(x, f, init):
        o = np.full((nch, A), init); f.at(o, ch3, x); return o
    w = red(xr, np.maximum, -np.inf) - red(xr, np.minimum, np.inf)
    h = red(yr, np.maximum, -np.inf) - red(yr, np.minimum, np.inf)
    best = np.argmin(w * h + 1e-9 * np.arange(A), axis=1)
    a = angs[best]; c, s = np.cos(a)[ch3], np.sin(a)[ch3]
    x = flat[:, 0] * c - flat[:, 1] * s; y = flat[:, 0] * s + flat[:, 1] * c
    W = w[np.arange(nch), best]; H = h[np.arange(nch), best]
    tall = H > W  # lay charts flat (wide) for the skyline packer
    t3 = tall[ch3]
    x, y = np.where(t3, y, x), np.where(t3, -x, y)
    W, H = np.where(tall, H, W), np.where(tall, W, H)
    out = np.stack([x, y], -1)
    mn = np.full((nch, 2), np.inf); np.minimum.at(mn, ch3, out)
    out -= mn[ch3]
    return out.reshape(-1, 3, 2), W, H


def _skyline(wc, hc, order, size):
    """Bottom-left skyline packing of integer rects (cells) into a size x size square.
    Returns (x, y) per rect or None if it does not fit."""
    sky = np.zeros(size, np.int64); X = np.zeros(len(wc), np.int64); Y = np.zeros(len(wc), np.int64)
    from numpy.lib.stride_tricks import sliding_window_view
    for i in order:
        w, h = int(wc[i]), int(hc[i])
        if w > size or h > size: return None
        win = sliding_window_view(sky, w).max(1)
        top = win + h
        ok = top <= size
        if not ok.any(): return None
        # lowest resulting top, then leftmost
        cand = np.where(ok, top, size * 4)
        x = int(np.argmin(cand))
        X[i], Y[i] = x, win[x]
        sky[x:x + w] = top[x]
    return X, Y


def pack(W, H, grid=GRID, gap=GAP, border=BORDER):
    """Find the largest uniform scale s (cells per metre) so that every chart (W x H metres) fits.
    Returns scale, X, Y (cell origins incl. border)."""
    n = len(W); inner = grid - 2 * border + gap  # the last gap may stick into the border area
    area = float(((W + 1e-9) * (H + 1e-9)).sum())
    hi = math.sqrt(inner * inner / max(area, 1e-12))   # perfect packing, no gaps
    hi = min(hi, (inner - gap) / max(W.max(), H.max(), 1e-9))
    lo = 0.0; best = None
    s = hi
    for it in range(18):
        wc = np.ceil(W * s - 1e-6).astype(np.int64) + gap; hc = np.ceil(H * s - 1e-6).astype(np.int64) + gap
        wc = np.maximum(wc, gap + 1); hc = np.maximum(hc, gap + 1)
        order = np.lexsort((-wc, -hc))
        r = _skyline(wc, hc, order, inner)
        if r is not None:
            lo = s; best = (s, r[0] + border, r[1] + border)
            if it == 0: break
        else:
            hi = s
        if best is not None and hi - lo < 0.01 * hi: break
        s = 0.5 * (lo + hi) if best is not None else s * 0.8
    if best is None:  # pathological: thousands of charts; one cell each
        raise RuntimeError("lightmap packing failed")
    return best


def overlap_offenders(uv, area, R=512):
    """Triangles involved in atlas overlaps: per overlapping pixel the smallest triangle."""
    cnt, pix, tri = raster_counts(uv * R, R, samples=True)
    bad = cnt[0][pix] > 1
    if not bad.any(): return np.zeros(0, np.int64)
    pix, tri = pix[bad], tri[bad]
    o = np.lexsort((area[tri], pix)); pix, tri = pix[o], tri[o]
    first = np.r_[True, pix[1:] != pix[:-1]]
    return np.unique(tri[first])


def unwrap(P, I, grid=GRID, gap=GAP, border=BORDER):
    """P (n,3), I (m,3). Returns uv (m,3,2) per triangle corner in 0..1, chart id (m,), info dict."""
    P = np.asarray(P, np.float64); I = np.asarray(I, np.int64)
    if len(I) == 0: return np.zeros((0, 3, 2)), np.zeros(0, np.int64), {"charts": 0}
    single = np.zeros(len(I), bool)
    for attempt in range(6):
        chart, UV, area = make_charts(P, I, single=single)
        nch = chart.max() + 1
        UVo, W, H = _orient(UV, chart, nch)
        s, X, Y = pack(W, H, grid, gap, border)
        uv = (UVo * s + np.stack([X, Y], -1)[chart][:, None, :]) / grid
        off = overlap_offenders(uv, area)
        if not len(off) or single[off].all(): break
        single[off] = True
    used = float((W * H).sum() * s * s / grid / grid)
    info = {"charts": int(nch), "fill": round(used, 3), "texels_per_m_at_128": round(float(s) * 128 / grid, 1)}
    if len(off): info["overlap_tris"] = int(len(off))
    return uv, chart, info


def split_vertices(I, chart, uvc):
    """Duplicate vertices used by more than one chart. Returns (src vertex per new vertex,
    new I, uv per new vertex)."""
    m = len(I); v = I.reshape(-1); c = np.repeat(chart, 3)
    key = v.astype(np.int64) * (int(chart.max()) + 1 if m else 1) + c
    uk, first, inv = np.unique(key, return_index=True, return_inverse=True)
    src = v[first]
    uv = uvc.reshape(-1, 2)[first]
    return src, inv.reshape(-1, 3), uv
