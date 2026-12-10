"""Top-down animation of a TrackingFrame slice (one possession / event) -> gif or mp4.

Works on any TrackingFrame (SportVU or CV): it only uses the schema columns, plus
`period` / `game_clock` / `shot_clock` for the caption when present.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import animation  # noqa: E402

from playread.court.draw import draw_court  # noqa: E402
from playread.court.spec import CourtSpec  # noqa: E402
from playread.data.schema import BALL  # noqa: E402

DEFAULT_TEAM_COLORS = ("#1f4e9c", "#c0392b")
BALL_COLOR = "#ff8c00"


@dataclass(frozen=True)
class TeamStyle:
    label: str
    color: str


@dataclass(frozen=True)
class Marker:
    """A labeled point drawn while start_frame <= frame <= end_frame (e.g. a screen point)."""

    x: float
    y: float
    label: str
    start_frame: int
    end_frame: int
    color: str = "#111111"


def _team_styles(df: pd.DataFrame, styles: dict[str, TeamStyle] | None) -> dict[str, TeamStyle]:
    teams = sorted(t for t in df["team_id"].unique() if t != BALL)
    out = dict(styles or {})
    for i, t in enumerate(teams):
        out.setdefault(t, TeamStyle(label=t, color=DEFAULT_TEAM_COLORS[i % 2]))
    return out


def _caption(fr: pd.DataFrame) -> str:
    r = fr.iloc[0]
    parts = []
    if "period" in fr and pd.notna(r["period"]):
        parts.append(f"Q{int(r['period'])}")
    if "game_clock" in fr and pd.notna(r["game_clock"]):
        m, s = divmod(float(r["game_clock"]), 60)
        parts.append(f"{int(m):02d}:{s:04.1f}")
    if "shot_clock" in fr and pd.notna(r["shot_clock"]):
        parts.append(f"shot {float(r['shot_clock']):.1f}")
    parts.append(f"t={r['t']:.2f}s")
    return "   ".join(parts)


def animate_frames(
    df: pd.DataFrame,
    spec: CourtSpec,
    out_path: Path,
    *,
    fps: float = 12.5,
    stride: int = 2,
    team_styles: dict[str, TeamStyle] | None = None,
    title: str = "",
    trail: int = 12,
    dpi: int = 90,
    highlights: dict[str, str] | None = None,
    markers: list[Marker] | None = None,
    frame_text: Callable[[int], str] | None = None,
    player_trails: dict[str, int] | None = None,
) -> Path:
    """Render `df` (one TrackingFrame slice) to `out_path` (.gif, or .mp4 if ffmpeg exists).

    `stride` keeps every n-th frame (SportVU is 25 Hz; stride 2 at 12.5 fps = real time).
    `highlights` maps entity_id -> label (ring + tag), `markers` adds labeled points for a
    frame range, `frame_text(frame)` adds a line under the caption, `player_trails` maps
    entity_id -> trail length in source frames (motion trail in the team color).
    """
    highlights = highlights or {}
    markers = markers or []
    out_path = Path(out_path)
    if out_path.suffix == ".gif":
        writer = animation.PillowWriter(fps=fps)
    elif out_path.suffix == ".mp4":
        if not animation.writers.is_available("ffmpeg"):
            raise RuntimeError("mp4 needs ffmpeg on PATH; use a .gif output instead")
        writer = animation.FFMpegWriter(fps=fps)
    else:
        raise ValueError(f"unsupported output format {out_path.suffix!r} (use .gif or .mp4)")
    frames = sorted(df["frame"].unique())[::stride]
    if not frames:
        raise ValueError("no frames to animate")
    by_frame = {f: g for f, g in df[df["frame"].isin(frames)].groupby("frame")}
    styles = _team_styles(df, team_styles)

    fig, ax = plt.subplots(figsize=(10, 6))
    draw_court(ax, spec)
    if title:
        ax.set_title(title, fontsize=11)
    caption = ax.text(0, -spec.half_width - 0.6, "", ha="center", va="top", fontsize=10)
    for t, st in styles.items():
        if t != BALL:
            ax.scatter([], [], s=120, color=st.color, label=st.label)
    ax.scatter([], [], s=60, color=BALL_COLOR, label="ball")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False)

    players = ax.scatter([], [], s=260, edgecolors="white", linewidths=1, zorder=3)
    ball = ax.scatter([], [], s=80, color=BALL_COLOR, edgecolors="black", zorder=5)
    (ball_trail,) = ax.plot([], [], color=BALL_COLOR, lw=1.5, alpha=0.6, zorder=4)
    rings = ax.scatter(
        [], [], s=520, facecolors="none", edgecolors="#f1c40f", linewidths=2.5, zorder=2
    )
    marker_art = ax.scatter([], [], s=140, marker="X", color="#111111", zorder=6)
    labels: list = []
    ball_hist: list[tuple[float, float]] = []
    player_trails = player_trails or {}
    pos = (
        df[df["entity_id"].isin(list(player_trails))]
        .set_index(["entity_id", "frame"])[["x", "y", "team_id"]]
        .sort_index()
    )
    trail_lines = {}
    for e in player_trails:
        if e in pos.index.get_level_values(0):
            team = pos.loc[e, "team_id"].iloc[0]
            (trail_lines[e],) = ax.plot(
                [], [], color=styles[team].color, lw=2.0, alpha=0.45, zorder=2.5
            )

    def update(i: int):
        fr = by_frame[frames[i]]
        pl = fr[fr["team_id"] != BALL]
        players.set_offsets(pl[["x", "y"]].to_numpy())
        players.set_color([styles[t].color for t in pl["team_id"]])
        for lab in labels:
            lab.remove()
        labels.clear()
        for x, y, j, e in pl[["x", "y", "jersey", "entity_id"]].itertuples(index=False):
            txt = j if isinstance(j, str) and j else str(e)[-2:]
            labels.append(
                ax.text(x, y, txt, ha="center", va="center", color="white", fontsize=7, zorder=4)
            )
        hl = pl[pl["entity_id"].isin(list(highlights))]
        rings.set_offsets(hl[["x", "y"]].to_numpy() if len(hl) else np.empty((0, 2)))
        for x, y, e in hl[["x", "y", "entity_id"]].itertuples(index=False):
            labels.append(
                ax.text(
                    x,
                    y + 0.85,
                    highlights[e],
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                    color="#111111",
                    zorder=7,
                    bbox=dict(boxstyle="round,pad=0.15", fc="#f1c40f", ec="none", alpha=0.9),
                )
            )
        f_now = frames[i]
        for e, ln in trail_lines.items():
            h = pos.loc[e]
            h = h[(h.index > f_now - player_trails[e]) & (h.index <= f_now)]
            ln.set_data(h["x"].to_numpy(), h["y"].to_numpy())
        live = [m for m in markers if m.start_frame <= f_now <= m.end_frame]
        marker_art.set_offsets([[m.x, m.y] for m in live] if live else np.empty((0, 2)))
        for m in live:
            labels.append(
                ax.text(m.x, m.y - 0.9, m.label, ha="center", va="top", fontsize=8, zorder=7)
            )
        b = fr[fr["team_id"] == BALL]
        if i == 0:
            ball_hist.clear()
        if len(b):
            bx, by = float(b["x"].iloc[0]), float(b["y"].iloc[0])
            z = b["z"].iloc[0]
            ball.set_offsets([[bx, by]])
            ball.set_sizes([40 + 12 * (float(z) if pd.notna(z) else 0.0)])
            ball_hist.append((bx, by))
        else:
            ball.set_offsets(np.empty((0, 2)))
        h = ball_hist[-trail:]
        ball_trail.set_data([p[0] for p in h], [p[1] for p in h])
        text = _caption(fr)
        if frame_text is not None:
            text += "\n" + frame_text(int(f_now))
        caption.set_text(text)
        return [
            players,
            ball,
            ball_trail,
            caption,
            rings,
            marker_art,
            *trail_lines.values(),
            *labels,
        ]

    anim = animation.FuncAnimation(fig, update, frames=len(frames), interval=1000 / fps)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out_path, writer=writer, dpi=dpi)
    plt.close(fig)
    return out_path
