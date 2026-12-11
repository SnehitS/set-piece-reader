"""2D radar of a tracks table (see `setpiece.schema`, canonical frame) on a half pitch.

Same orientation as `corner_plot`: goal at the top, canonical flag (105, 0) top-right.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.figure import Figure
from mplsoccer import VerticalPitch

from setpiece.pitch import PITCH_LENGTH, PITCH_WIDTH
from setpiece.schema import FPS, validate_tracks

TEAM_STYLE = {
    "att": {"color": "#EF0107", "edgecolor": "white", "s": 110, "marker": "o", "zorder": 4},
    "def": {"color": "#FFFFFF", "edgecolor": "#0B1F4D", "s": 110, "marker": "o", "zorder": 4},
    "ref": {"color": "#222222", "edgecolor": "#222222", "s": 50, "marker": "D", "zorder": 3},
    "unknown": {"color": "#AAAAAA", "edgecolor": "#555555", "s": 80, "marker": "o", "zorder": 3},
}
GK_STYLE = {"color": "#7CFC00", "edgecolor": "#0B1F4D", "s": 130, "marker": "s", "zorder": 4}
BALL_COLOUR = "#FFE000"
VIEW_MIN_X = 70.0


def _make_pitch(figsize=(9.0, 6.4)):
    pitch = VerticalPitch(
        pitch_type="custom", pitch_length=PITCH_LENGTH, pitch_width=PITCH_WIDTH, half=True,
        pad_bottom=-(VIEW_MIN_X - PITCH_LENGTH / 2), pad_top=3, pad_left=3, pad_right=3,
        pitch_color="#2E7D32", line_color="#E8F5E9", linewidth=1.2, goal_type="box",
    )
    fig, ax = pitch.draw(figsize=figsize)
    fig.subplots_adjust(top=0.92, bottom=0.02, left=0.02, right=0.98)
    return pitch, fig, ax


def _frame_rows(tracks: pd.DataFrame, frame: int) -> pd.DataFrame:
    return tracks[(tracks["frame"] == frame) & tracks["x"].notna() & tracks["y"].notna()]


def _nearest_frame(tracks: pd.DataFrame, t: float) -> int:
    ft = tracks.groupby("frame")["t"].first()
    return int(ft.index[np.argmin(np.abs(ft.to_numpy() - t))])


def _player_offsets(rows: pd.DataFrame, gk: bool, team: str | None = None) -> np.ndarray:
    m = rows["kind"].eq("goalkeeper") if gk else rows["kind"].isin(["player", "referee"])
    if team is not None:
        m &= rows["team"].eq(team)
    r = rows[m]
    return np.c_[r["y"].to_numpy(), r["x"].to_numpy()]  # VerticalPitch axes = (pitch y, x)


def _ball_trail(tracks: pd.DataFrame, frame: int, n_frames: int) -> np.ndarray:
    b = tracks[(tracks["kind"] == "ball") & tracks["frame"].between(frame - n_frames, frame)]
    b = b.dropna(subset=["x", "y"]).sort_values("frame")
    return np.c_[b["y"].to_numpy(), b["x"].to_numpy()]


def _time_label(t: float) -> str:
    return f"t = {t:+.2f} s" + ("  (kick)" if abs(t) < 0.5 / FPS else "")


class _Artists:
    """Scatter/line artists updated per frame."""

    def __init__(self, ax, title: str | None):
        empty = np.empty((0, 2))
        self.teams = {
            team: ax.scatter([], [], **st) for team, st in TEAM_STYLE.items()
        }
        self.gk = ax.scatter([], [], **GK_STYLE)
        (self.trail,) = ax.plot([], [], color=BALL_COLOUR, lw=2.0, alpha=0.75, zorder=5)
        self.ball = ax.scatter([], [], s=60, color=BALL_COLOUR, edgecolor="black", lw=0.8,
                               zorder=6)
        for sc in [*self.teams.values(), self.gk, self.ball]:
            sc.set_offsets(empty)
        self.labels: list = []
        self.ax = ax
        self.time_text = ax.text(
            0.02, 0.97, "", transform=ax.transAxes, ha="left", va="top", fontsize=12,
            color="white", fontweight="bold", zorder=7,
            bbox={"boxstyle": "round,pad=0.3", "fc": "black", "alpha": 0.45, "ec": "none"},
        )
        if title:
            ax.set_title(title, fontsize=12)

    def update(self, tracks: pd.DataFrame, frame: int, trail_frames: int, names: bool):
        rows = _frame_rows(tracks, frame)
        for team, sc in self.teams.items():
            sc.set_offsets(_player_offsets(rows, gk=False, team=team).reshape(-1, 2))
        self.gk.set_offsets(_player_offsets(rows, gk=True).reshape(-1, 2))
        trail = _ball_trail(tracks, frame, trail_frames)
        self.trail.set_data(trail[:, 0], trail[:, 1])
        now = rows[rows["kind"] == "ball"]
        self.ball.set_offsets(np.c_[now["y"].to_numpy(), now["x"].to_numpy()].reshape(-1, 2))
        for lab in self.labels:
            lab.remove()
        self.labels = []
        if names:
            named = rows[(rows["kind"] != "ball") & rows["name"].fillna("").ne("")]
            for _, r in named.iterrows():
                self.labels.append(self.ax.text(
                    r["y"], r["x"] + 1.3, r["name"], ha="center", va="bottom", fontsize=6.5,
                    color="white", zorder=6,
                ))
        t = float(tracks.loc[tracks["frame"] == frame, "t"].iloc[0])
        self.time_text.set_text(_time_label(t))
        return [*self.teams.values(), self.gk, self.trail, self.ball, self.time_text, *self.labels]


def plot_frame(
    tracks: pd.DataFrame,
    t: float = 0.0,
    trail_seconds: float = 1.0,
    names: bool = True,
    title: str | None = None,
) -> Figure:
    """Static radar of the frame nearest to time `t` (seconds relative to the kick)."""
    tracks = validate_tracks(tracks)
    _, fig, ax = _make_pitch()
    art = _Artists(ax, title)
    art.update(tracks, _nearest_frame(tracks, t), round(trail_seconds * FPS), names)
    return fig


def animate_tracks(
    tracks: pd.DataFrame,
    out_path: str | Path,
    fps: int = 25,
    trail_seconds: float = 1.0,
    names: bool = True,
    title: str | None = None,
    dpi: int = 80,
) -> Path:
    """Animate every frame of `tracks` to `out_path` (.gif via Pillow, .mp4 via ffmpeg).

    If `.mp4` is requested but ffmpeg is not on PATH, a `.gif` is written next to it
    instead; the actual path written is returned.
    """
    tracks = validate_tracks(tracks).sort_values(["frame", "track_id"])
    frames = sorted(tracks["frame"].unique().tolist())
    if not frames:
        raise ValueError("tracks table is empty")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".mp4" and shutil.which("ffmpeg"):
        writer = FFMpegWriter(fps=fps)
    else:
        if out.suffix.lower() != ".gif":
            out = out.with_suffix(".gif")
        writer = PillowWriter(fps=fps)

    _, fig, ax = _make_pitch()
    art = _Artists(ax, title)
    trail_frames = round(trail_seconds * FPS)
    anim = FuncAnimation(
        fig, lambda f: art.update(tracks, f, trail_frames, names), frames=frames,
        interval=1000 / fps, blit=False,
    )
    anim.save(str(out), writer=writer, dpi=dpi)
    plt.close(fig)
    return out
