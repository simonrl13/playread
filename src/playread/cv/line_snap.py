"""Refine a court -> image homography by snapping court lines to the edges of the floor paint.

Start from an approximate homography (the camera tracker's), find the boundaries of the
painted areas (on the g1 floor: blue keys, free-throw circles, center circle and
out-of-bounds bands on light wood), and move the homography so the court lines that are
paint boundaries land on them. Used to pre-label court keypoints.

Which court lines are paint boundaries depends on the floor design, so it is configured
(`SnapConfig.parts`). Lines that are only thin painted lines (the 3-point line, the
half-court line) are left out by default: on blurry 720p video they are hard to tell from
wood grain.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from playread.court.homography import project
from playread.court.spec import CourtSpec

PARTS = (
    "outline",  # sidelines and baselines
    "half_line",
    "center_circle",
    "key_sides",  # key side lines, baseline to free-throw line
    "ft_lines",
    "ft_circle_outer",  # half of the free-throw circle toward center court
    "ft_circle_inner",
    "three_pt",  # corner lines and arc
)


@dataclass(frozen=True)
class SnapConfig:
    paint_lo: tuple[int, int, int] = (95, 70, 40)  # HSV range of the painted areas (blue)
    paint_hi: tuple[int, int, int] = (130, 255, 255)
    min_blob_px: int = 400  # painted blobs smaller than this are ignored
    court_margin_m: float = 0.8  # evidence only this close to the starting court
    people_pad_px: int = 6  # detection boxes grown by this before masking
    step_m: float = 0.1  # court lines sampled every step_m
    parts: tuple[str, ...] = ("outline", "center_circle", "key_sides", "ft_circle_outer")
    search_px: int = 40  # coarse search: image shifts up to this
    search_step_px: int = 4
    stages: tuple[tuple[float, float], ...] = ((30.0, 6.0), (10.0, 2.0))  # (cap px, scale px)
    prior_px: float = 60.0  # weak pull of the control points toward the coarse start
    support_px: float = 3.0  # a line sample this close to paint edge counts as supported
    min_support: float = 0.5  # share of supported samples below which the fit is not trusted


def court_curves(
    spec: CourtSpec, step_m: float = 0.1, parts: tuple[str, ...] = PARTS
) -> list[np.ndarray]:
    """Court lines (polylines of court points, meters, sampled every step_m) of the given
    `parts` (names in PARTS)."""
    unknown = set(parts) - set(PARTS)
    if unknown:
        raise ValueError(f"unknown court parts: {sorted(unknown)}")
    L, W = spec.half_length, spec.half_width

    def seg(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(int(np.ceil(np.linalg.norm(b - a) / step_m)), 1)
        return a + (b - a) * np.linspace(0, 1, n + 1)[:, None]

    def arc(c, r, t0, t1):
        n = max(int(np.ceil(abs(t1 - t0) * r / step_m)), 2)
        t = np.linspace(t0, t1, n + 1)
        return np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]

    out: list[np.ndarray] = []
    if "outline" in parts:
        out += [seg((-L, -W), (L, -W)), seg((-L, W), (L, W))]
        out += [seg((-L, -W), (-L, W)), seg((L, -W), (L, W))]
    if "half_line" in parts:
        out.append(seg((0, -W), (0, W)))
    if "center_circle" in parts:
        out.append(arc((0.0, 0.0), spec.center_circle_radius, 0, 2 * np.pi))
    kw, c3 = spec.key_width / 2, spec.three_pt_corner
    phi = np.arcsin(c3 / spec.three_pt_radius)
    for s in (-1, 1):
        b, ft = s * L, s * (L - spec.key_length)
        toward_center = np.pi / 2 if s > 0 else -np.pi / 2  # outer half faces x = 0
        if "key_sides" in parts:
            out += [seg((b, -kw), (ft, -kw)), seg((b, kw), (ft, kw))]
        if "ft_lines" in parts:
            out.append(seg((ft, -kw), (ft, kw)))
        r = spec.ft_circle_radius
        if "ft_circle_outer" in parts:
            out.append(arc((ft, 0.0), r, toward_center, toward_center + np.pi))
        if "ft_circle_inner" in parts:
            out.append(arc((ft, 0.0), r, toward_center + np.pi, toward_center + 2 * np.pi))
        if "three_pt" in parts:
            jx = s * (L - spec.three_pt_corner_depth)
            out += [seg((b, -c3), (jx, -c3)), seg((b, c3), (jx, c3))]
            rx = s * (L - spec.rim_from_baseline)
            t0, t1 = (np.pi - phi, np.pi + phi) if s > 0 else (-phi, phi)
            out.append(arc((rx, 0.0), spec.three_pt_radius, t0, t1))
    return out


def paint_edges(
    img: np.ndarray,
    cfg: SnapConfig,
    mask_boxes=(),
    near_court: np.ndarray | None = None,
) -> np.ndarray:
    """uint8 0/1 map of the boundaries of the painted floor areas. Holes in the paint (white
    lettering, logos) are filled first, so they leave no edges. `mask_boxes` (x0, y0, x1, y1:
    players, overlays) and pixels outside `near_court` (0/1 map) are cleared."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    paint = cv2.inRange(hsv, np.array(cfg.paint_lo), np.array(cfg.paint_hi))
    k5 = np.ones((5, 5), np.uint8)
    paint = cv2.morphologyEx(cv2.morphologyEx(paint, cv2.MORPH_OPEN, k5), cv2.MORPH_CLOSE, k5)
    contours, _ = cv2.findContours(paint, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(paint)
    big = [c for c in contours if cv2.contourArea(c) >= cfg.min_blob_px]
    cv2.drawContours(filled, big, -1, 255, thickness=cv2.FILLED)
    edges = cv2.morphologyEx(filled, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    h, w = edges.shape
    edges[[0, -1], :] = False  # the image border is not a paint edge
    edges[:, [0, -1]] = False
    ev = edges.astype(np.uint8)
    for x0, y0, x1, y1 in mask_boxes:
        ev[max(int(y0), 0) : min(int(y1), h), max(int(x0), 0) : min(int(x1), w)] = 0
    if near_court is not None:
        ev &= near_court
    return ev


def near_court_mask(H: np.ndarray, spec: CourtSpec, shape: tuple[int, int], margin_m: float):
    """0/1 map of pixels within margin_m of the court under homography H (court -> image)."""
    h, w = shape[:2]
    L, W = spec.half_length + margin_m, spec.half_width + margin_m
    edge = np.r_[
        np.c_[np.linspace(-L, L, 60), np.full(60, -W)],
        np.c_[np.full(30, L), np.linspace(-W, W, 30)],
        np.c_[np.linspace(L, -L, 60), np.full(60, W)],
        np.c_[np.full(30, -L), np.linspace(W, -W, 30)],
    ]
    z = np.c_[edge, np.ones(len(edge))] @ np.asarray(H, float).T
    m = np.zeros((h, w), np.uint8)
    front = z[:, 2] > 1e-9
    if front.sum() < 3:
        return m
    uv = np.clip(z[front, :2] / z[front, 2:3], -4 * w, 5 * w)  # keep fillPoly in int range
    cv2.fillPoly(m, [uv.round().astype(np.int32)], 1)
    return m


def _sample(dist: np.ndarray, uv: np.ndarray, cap: float) -> np.ndarray:
    h, w = dist.shape
    out = np.full(len(uv), cap)
    ok = np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1)
    ok &= (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
    if ok.any():
        # Exact bilinear interpolation. cv2.remap snaps positions to 1/32 px, which makes the
        # small finite-difference steps of the solver see a zero gradient.
        x, y = uv[ok, 0], uv[ok, 1]
        x0 = np.minimum(np.floor(x).astype(int), w - 2)
        y0 = np.minimum(np.floor(y).astype(int), h - 2)
        fx, fy = x - x0, y - y0
        m = (
            dist[y0, x0] * (1 - fx) * (1 - fy)
            + dist[y0, x0 + 1] * fx * (1 - fy)
            + dist[y0 + 1, x0] * (1 - fx) * fy
            + dist[y0 + 1, x0 + 1] * fx * fy
        )
        out[ok] = np.minimum(m, cap)
    return out


def _four_point_H(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Homography mapping 4 points `src` to `dst` (float64, h33 = 1)."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst, strict=True):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.r_[np.linalg.solve(np.array(A), np.array(b)), 1.0].reshape(3, 3)


@dataclass(frozen=True)
class SnapResult:
    H: np.ndarray  # refined court -> image
    support: float  # share of visible line samples within support_px of a paint edge
    support_start: float  # the same for the starting homography
    shift_px: tuple[float, float]  # coarse search result
    moved_px: float  # largest control-point move after the coarse shift
    n_samples: int
    trusted: bool  # support >= cfg.min_support


def snap_homography(
    H0: np.ndarray,
    evidence: np.ndarray,
    spec: CourtSpec,
    cfg: SnapConfig = SnapConfig(),
    valid: np.ndarray | None = None,
) -> SnapResult:
    """Refine H0 (court -> image) so the configured court lines land on `evidence` (0/1).

    `valid` (0/1 map) marks pixels where a line could be seen (not under a player or an
    overlay); line samples elsewhere are left out. A coarse search over image shifts comes
    first, then a robust least-squares fit moves four image control points around the
    visible lines (8 degrees of freedom) with a weak pull toward the coarse start."""
    H0 = np.asarray(H0, float)
    h, w = evidence.shape
    dist = cv2.distanceTransform((1 - evidence).astype(np.uint8), cv2.DIST_L2, 5)
    Q = np.vstack(court_curves(spec, cfg.step_m, cfg.parts))
    z = np.c_[Q, np.ones(len(Q))] @ H0.T
    uv0 = z[:, :2] / z[:, 2:3]
    vis = (z[:, 2] > 0) & (uv0[:, 0] >= 0) & (uv0[:, 0] < w) & (uv0[:, 1] >= 0)
    vis &= uv0[:, 1] < h
    if valid is not None and vis.any():
        idx = np.flatnonzero(vis)
        keep = valid[uv0[idx, 1].astype(int), uv0[idx, 0].astype(int)] > 0
        vis[idx[~keep]] = False
    Q = Q[vis]
    if len(Q) < 50:
        return SnapResult(H0, 0.0, 0.0, (0.0, 0.0), 0.0, len(Q), False)

    def support(H):
        return float((_sample(dist, project(H, Q), 99.0) <= cfg.support_px).mean())

    # Coarse: best image shift on a capped chamfer cost.
    cap0 = cfg.stages[0][0]
    best, shift = np.inf, (0.0, 0.0)
    r = np.arange(-cfg.search_px, cfg.search_px + 1, cfg.search_step_px, dtype=float)
    p0 = project(H0, Q)
    for dx in r:
        for dy in r:
            c = _sample(dist, p0 + (dx, dy), cap0).mean() + 1e-3 * np.hypot(dx, dy)
            if c < best:
                best, shift = c, (dx, dy)
    H1 = np.array([[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1.0]]) @ H0

    p = project(H1, Q)
    (x0, y0), (x1, y1) = p.min(0), p.max(0)
    ctrl = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)

    def H_of(d):  # float64 throughout: the solver's finite-difference steps are ~1e-8
        return _four_point_H(ctrl, ctrl + d.reshape(4, 2)) @ H1

    d = np.zeros(8)
    wprior = np.sqrt(len(Q) / 8.0) / cfg.prior_px
    for cap, scale in cfg.stages:
        dist_s = cv2.GaussianBlur(dist, (0, 0), scale / 2)

        def res(d, dist_s=dist_s, cap=cap):
            return np.r_[_sample(dist_s, project(H_of(d), Q), cap), d * wprior]

        d = least_squares(res, d, loss="soft_l1", f_scale=scale, diff_step=0.05, x_scale=10.0).x
    H = H_of(d)
    H = H / H[2, 2]
    s = support(H)
    return SnapResult(
        H, s, support(H0), shift, float(np.abs(d).max()), len(Q), s >= cfg.min_support
    )
