"""Pictures of attacking spacing: one chart per game, and a top-down clip of one attack.
Drawn from tracking data only (no broadcast footage), so they can be published."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import animation  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

from playread.court.draw import draw_court  # noqa: E402
from playread.court.spec import CourtSpec  # noqa: E402
from playread.data.schema import BALL  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
OFFENSE, DEFENSE = "#257de0", "#9a9a9a"
TEAM_COLORS = ("#257de0", "#f47230")


def _bare(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=10)


def spacing_chart(
    attacks: pd.DataFrame, summary: pd.DataFrame, names: dict[str, str], out: Path, *, title: str,
    subtitle: str, footer: str,
) -> Path:  # fmt: skip
    """One dot per attack, one row per team, with the team median and its 95% interval."""
    fig, ax = plt.subplots(figsize=(9, 4.4))
    fig.subplots_adjust(left=0.15, right=0.96, top=0.76, bottom=0.25)
    rng = np.random.default_rng(0)
    for i, (team, name) in enumerate(names.items()):
        y, color = len(names) - 1 - i, TEAM_COLORS[i]
        v = attacks.loc[attacks["offense"] == team, "spacing"].to_numpy()
        r = summary.set_index("team_id").loc[team]
        ax.scatter(
            v, y + rng.uniform(-0.16, 0.16, len(v)), s=62, color=color, alpha=0.6,
            edgecolors="white", linewidths=1.2, zorder=3,
        )  # fmt: skip
        ax.plot([r["spacing_lo"], r["spacing_hi"]], [y - 0.31] * 2, color=INK, lw=2, zorder=4)
        ax.plot(r["spacing"], y - 0.31, "o", color=INK, ms=8, mec="white", mew=1.5, zorder=5)
        label = f"median {r['spacing']:.1f} m"
        ax.text(r["spacing_hi"] + 0.1, y - 0.31, label, va="center", color=INK, fontsize=10)
        ax.text(-0.02, y + 0.03, name, transform=ax.get_yaxis_transform(), ha="right",
                color=INK, fontsize=12, fontweight="bold")  # fmt: skip
        ax.text(-0.02, y - 0.17, f"{len(v)} attacks", transform=ax.get_yaxis_transform(),
                ha="right", color=MUTED, fontsize=9)  # fmt: skip
    ax.set_yticks([])
    ax.set_ylim(-0.55, len(names) - 0.6)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("average distance between the five attackers (m)", color=MUTED, fontsize=10)
    _bare(ax)
    fig.text(0.03, 0.93, title, fontsize=14.5, fontweight="bold", color=INK)
    fig.text(0.03, 0.865, subtitle, fontsize=10.5, color=MUTED)
    fig.text(0.03, 0.03, footer, fontsize=8.5, color=MUTED, linespacing=1.4)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


def spacing_clip(
    tracking: pd.DataFrame, moments: pd.DataFrame, spec: CourtSpec, out: Path, *, offense: str,
    title: str, fps: float, names: tuple[str, str], smooth: int = 5, footer: str = "",
) -> Path:  # fmt: skip
    """Top-down clip of consecutive `moments` (rows of plays.spacing.spacing_frames) with the
    attackers' shape shaded and the spacing drawn over time. Positions get a centered running
    median over `smooth` frames, for display only; the numbers are the unsmoothed ones,
    averaged over the same window."""
    frames = moments["frame"].to_numpy()
    p = tracking[(tracking["team_id"] != BALL) & tracking["frame"].isin(frames)]
    p = p.sort_values(["entity_id", "frame"]).copy()
    for c in ("x", "y"):
        g = p.groupby("entity_id")[c]
        p[c] = g.transform(lambda s: s.rolling(smooth, center=True, min_periods=1).median())
    t = moments["t"].to_numpy() - moments["t"].iloc[0]
    val = moments["spacing"].rolling(smooth, center=True, min_periods=1).mean().to_numpy()
    side = np.sign(p["x"].median())

    fig = plt.figure(figsize=(9, 5))
    ax = fig.add_axes([0.02, 0.07, 0.52, 0.78])
    draw_court(ax, spec, floor="#f7f3ea", color="#b9b2a3", lw=1.4, margin=0.6)
    ax.set_xlim(*sorted((side * -1.5, side * (spec.half_length + 0.6))))
    lx = fig.add_axes([0.62, 0.17, 0.34, 0.33])
    lx.set_xlim(0, t[-1])
    lo, hi = np.floor(val.min() - 0.5), np.ceil(val.max() + 0.5)
    lx.set_ylim(lo, hi)
    lx.set_yticks(np.arange(lo, hi + 1))
    lx.grid(axis="y", color=GRID, lw=0.8)
    lx.set_xlabel("seconds", color=MUTED, fontsize=10)
    _bare(lx)
    lx.plot(t, val, color=GRID, lw=2)
    (line,) = lx.plot([], [], color=OFFENSE, lw=2.5)
    (dot,) = lx.plot([], [], "o", color=OFFENSE, ms=8, mec="white", mew=1.5)
    fig.text(0.03, 0.925, title, fontsize=14, fontweight="bold", color=INK)
    fig.text(0.62, 0.79, "average distance between attackers", fontsize=10.5, color=MUTED)
    big = fig.text(0.62, 0.66, "", fontsize=34, fontweight="bold", color=INK)
    fig.text(0.03, 0.02, footer, fontsize=8.5, color=MUTED)
    (hull,) = ax.fill([0], [0], color=OFFENSE, alpha=0.16, lw=0, zorder=2)
    (edges,) = ax.plot([], [], color=OFFENSE, lw=1, alpha=0.45, zorder=2)
    dfn = ax.scatter([], [], s=150, color=DEFENSE, edgecolors="white", linewidths=1.5, zorder=3)
    att = ax.scatter([], [], s=210, color=OFFENSE, edgecolors="white", linewidths=1.5, zorder=4)
    dfn.set_label(names[1])
    att.set_label(names[0])
    fig.legend(handles=[att, dfn], loc="upper left", bbox_to_anchor=(0.61, 0.64), ncol=2,
               frameon=False, fontsize=10, labelcolor=INK, handletextpad=0.2)  # fmt: skip
    by = dict(tuple(p.groupby("frame")))

    def update(i: int):
        g = by[frames[i]]
        a = g.loc[g["team_id"] == offense, ["x", "y"]].to_numpy()
        att.set_offsets(a)
        dfn.set_offsets(g.loc[g["team_id"] != offense, ["x", "y"]].to_numpy())
        hull.set_xy(a[ConvexHull(a).vertices])
        pairs = [(a[j], a[k], [np.nan] * 2) for j in range(len(a)) for k in range(j)]
        edges.set_data(*np.array(pairs, float).reshape(-1, 2).T)
        line.set_data(t[: i + 1], val[: i + 1])
        dot.set_data([t[i]], [val[i]])
        big.set_text(f"{val[i]:.1f} m")
        return att, dfn, hull, edges, line, dot, big

    anim = animation.FuncAnimation(fig, update, frames=len(frames))
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=animation.PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    return out
