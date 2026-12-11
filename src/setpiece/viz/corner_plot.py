"""2D diagram of a CornerRecord on a half pitch (mplsoccer).

The pitch is drawn vertically with the goal at the top. In the canonical frame the
corner is taken from the (105, 0) flag, which appears at the top-RIGHT. With
`true_side=True` positions are un-mirrored with `pitch.from_canonical`, so LEFT
corners appear from the top-left flag, as seen by Arsenal attacking upward.

Axes data coordinates of mplsoccer's VerticalPitch are (pitch y, pitch x), with the
horizontal axis inverted; use `_axy` when drawing with raw matplotlib calls.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from mplsoccer import VerticalPitch

from setpiece.features.zones import (
    EDGE_BOX_MIN_X,
    PEN_SPOT_BAND_X,
    SHORT_RADIUS,
    Zone,
    zone_of,
)
from setpiece.pitch import (
    CANONICAL_FLAG,
    FAR_POST_Y,
    HALF_WIDTH,
    NEAR_POST_Y,
    PEN_BOX_X,
    PEN_BOX_Y,
    PITCH_LENGTH,
    PITCH_WIDTH,
    SIX_YARD_X,
    SIX_YARD_Y,
    from_canonical,
)
from setpiece.schema import CornerRecord, PlayerPos

ARS_RED = "#EF0107"
DEF_FILL = "#FFFFFF"
DEF_EDGE = "#0B1F4D"
GK_FILL = "#7CFC00"
TAKER_RING = "#FFC400"
CONTACT_COLOUR = "#FFD400"
BALL_PATH_COLOUR = "#FF8C00"
ZONE_LINE = "#9AA7B8"
ZONE_TEXT = "#5B6B80"

# Run vocabulary (CLAUDE.md stage 5) -> (colour, linestyle).
RUN_STYLES: dict[str, tuple[str, str]] = {
    "NEAR_POST_RUN": ("#1F77B4", "-"),
    "FAR_POST_RUN": ("#9467BD", "-"),
    "CENTRAL_ATTACK": ("#D62728", "-"),
    "PEEL_OFF": ("#2CA02C", "-"),
    "GK_SCREEN": ("#111111", ":"),
    "BLOCKER": ("#8C564B", "--"),
    "EDGE_RECYCLE": ("#17BECF", "-."),
    "SHORT_OPTION": ("#E377C2", "-."),
    "DECOY": ("#7F7F7F", "--"),
}
_DEFAULT_RUN_STYLE = ("#444444", "-")

# Label anchor per zone, canonical frame.
ZONE_LABEL_POS: dict[Zone, tuple[float, float]] = {
    Zone.NEAR_POST: (96.75, 22.0),
    Zone.GK_AREA: (102.25, 34.0),
    Zone.PEN_SPOT: (91.0, 34.0),
    Zone.FAR_POST: (96.75, 46.0),
    Zone.EDGE_BOX: (81.5, 34.0),
    Zone.SHORT: (92.0, 4.0),
    Zone.BEYOND_FAR: (97.0, 61.0),
}

# View window (pitch x) shown below the goal line.
VIEW_MIN_X = 70.0


def _zone_segments() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Zone boundary segments (canonical frame) not already drawn as pitch markings."""
    segs = [
        # near/far post channels, x >= PEN_SPOT_BAND_X inside the box
        ((PEN_SPOT_BAND_X, NEAR_POST_Y), (PITCH_LENGTH, NEAR_POST_Y)),
        ((PEN_SPOT_BAND_X, FAR_POST_Y), (PITCH_LENGTH, FAR_POST_Y)),
        # GK_AREA / PEN_SPOT split
        ((SIX_YARD_X, NEAR_POST_Y), (SIX_YARD_X, FAR_POST_Y)),
        # depth band at 94 m across the box
        ((PEN_SPOT_BAND_X, PEN_BOX_Y[0]), (PEN_SPOT_BAND_X, PEN_BOX_Y[1])),
        # central strip of the deep band (88.5..94)
        ((PEN_BOX_X, SIX_YARD_Y[0]), (PEN_SPOT_BAND_X, SIX_YARD_Y[0])),
        ((PEN_BOX_X, SIX_YARD_Y[1]), (PEN_SPOT_BAND_X, SIX_YARD_Y[1])),
        # edge of box band
        ((EDGE_BOX_MIN_X, PEN_BOX_Y[0]), (EDGE_BOX_MIN_X, PEN_BOX_Y[1])),
        ((EDGE_BOX_MIN_X, PEN_BOX_Y[0]), (PEN_BOX_X, PEN_BOX_Y[0])),
        ((EDGE_BOX_MIN_X, PEN_BOX_Y[1]), (PEN_BOX_X, PEN_BOX_Y[1])),
        # beyond far: extend the box side line to the goal line is already a marking;
        # extend it back from the box corner to the touchline at x = PEN_BOX_X
        ((PEN_BOX_X, PEN_BOX_Y[1]), (PEN_BOX_X, PITCH_WIDTH)),
    ]
    return segs


def _short_arc(n: int = 60) -> np.ndarray:
    """SHORT boundary: circle of SHORT_RADIUS around the flag, outside the box, y < 34."""
    fx, fy = CANONICAL_FLAG
    ang = np.linspace(np.pi / 2, np.pi, n)  # from +y (up the touchline) to -x (back)
    pts = np.c_[fx + SHORT_RADIUS * np.cos(ang), fy + SHORT_RADIUS * np.sin(ang)]
    keep = ~((pts[:, 0] >= PEN_BOX_X) & (pts[:, 1] >= PEN_BOX_Y[0])) & (pts[:, 1] < HALF_WIDTH)
    return pts[keep]


class _Frame:
    """Maps canonical points to display points (identity or un-mirror to true side)."""

    def __init__(self, side: str, true_side: bool):
        self.side = side
        self.true_side = true_side

    def __call__(self, xy) -> np.ndarray:
        a = np.asarray(xy, dtype=float)
        return from_canonical(a, self.side) if self.true_side else a.copy()


def _axy(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pitch (x, y) -> VerticalPitch axes data (pitch y, pitch x)."""
    pts = np.atleast_2d(pts)
    return pts[:, 1], pts[:, 0]


def _draw_zones(ax, frame: _Frame, target: Zone | None) -> None:
    # shade the target zone using the zone function itself (exact, no duplicated geometry)
    if target is not None:
        xs = np.linspace(VIEW_MIN_X, PITCH_LENGTH, 220)
        ys = np.linspace(0, PITCH_WIDTH, 300)
        gx, gy = np.meshgrid(xs, ys)
        mask = np.vectorize(lambda x, y: zone_of(x, y) == target)(gx, gy).astype(float)
        disp = frame(np.stack([gx, gy], axis=-1))
        ax.contourf(
            disp[..., 1], disp[..., 0], mask, levels=[0.5, 1.5],
            colors=[ARS_RED], alpha=0.10, zorder=1,
        )
    for a, b in _zone_segments():
        seg = frame(np.array([a, b]))
        ax.plot(*_axy(seg), color=ZONE_LINE, lw=0.9, ls=(0, (4, 3)), alpha=0.8, zorder=1.5)
    arc = frame(_short_arc())
    ax.plot(*_axy(arc), color=ZONE_LINE, lw=0.9, ls=(0, (4, 3)), alpha=0.8, zorder=1.5)
    for z, pos in ZONE_LABEL_POS.items():
        px, py = _axy(frame(np.array(pos)))
        is_t = z == target
        ax.text(
            px[0], py[0], z.value.replace("_", " "),
            ha="center", va="center", fontsize=7.5 if not is_t else 8.5,
            color=ARS_RED if is_t else ZONE_TEXT, alpha=0.95 if is_t else 0.75,
            fontweight="bold" if is_t else "normal", zorder=1.6,
        )


def _find_taker(record: CornerRecord) -> PlayerPos | None:
    atts = record.setup.attackers
    tid = record.setup.taker_track_id
    if tid is not None:
        for p in atts:
            if p.track_id == tid:
                return p
    if record.taker:
        for p in atts:
            if p.name and p.name.lower() == record.taker.lower():
                return p
    if atts:
        d = [np.hypot(p.x - CANONICAL_FLAG[0], p.y - CANONICAL_FLAG[1]) for p in atts]
        i = int(np.argmin(d))
        if d[i] <= 5.0:
            return atts[i]
    return None


def _label(ax, x, y, text, colour="#111111", dy=1.6):
    ax.text(
        x, y + dy, text, ha="center", va="bottom", fontsize=7, color=colour, zorder=6,
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.65},
    )


def plot_corner(
    record: CornerRecord,
    true_side: bool = False,
    ball_path: Sequence[Sequence[float]] | None = None,
    show_zones: bool = True,
    figsize: tuple[float, float] = (10.0, 7.4),
) -> Figure:
    """Draw `record` (canonical coordinates) and return the matplotlib Figure.

    `ball_path`: optional list of canonical (x, y) points for the ball's ground track.
    `true_side`: un-mirror to the real corner side (L corners from the top-left flag).
    """
    frame = _Frame(record.side, true_side)
    pitch = VerticalPitch(
        pitch_type="custom", pitch_length=PITCH_LENGTH, pitch_width=PITCH_WIDTH,
        half=True, pad_bottom=-(VIEW_MIN_X - PITCH_LENGTH / 2), pad_top=3, pad_left=3,
        pad_right=3, line_color="#5A5A5A", pitch_color="#F4F7F0", linewidth=1.2,
        goal_type="box", line_zorder=1.2,
    )
    fig, ax = pitch.draw(figsize=figsize)
    fig.subplots_adjust(top=0.875, bottom=0.135, left=0.02, right=0.98)

    if ball_path is None:
        ball_path = record.ball_path

    if show_zones:
        _draw_zones(ax, frame, record.target_zone)

    # ball path
    if ball_path:
        bp = frame(np.asarray(ball_path, dtype=float))
        ax.plot(*_axy(bp), color=BALL_PATH_COLOUR, lw=2.0, ls=(0, (1, 1.5)), zorder=3)
        ax.scatter(*_axy(bp[-1:]), s=30, color=BALL_PATH_COLOUR, zorder=3)

    # runs
    run_types_seen: dict[str, tuple[str, str]] = {}
    for r in record.runs:
        colour, ls = RUN_STYLES.get(r.type, _DEFAULT_RUN_STYLE)
        run_types_seen.setdefault(r.type, (colour, ls))
        se = frame(np.array([r.start, r.end]))
        (sx,), (sy,) = _axy(se[0])
        (ex,), (ey,) = _axy(se[1])
        if np.hypot(ex - sx, ey - sy) < 0.4:  # static role (e.g. GK_SCREEN): ring
            ax.scatter(sx, sy, s=420, facecolor="none", edgecolor=colour, lw=1.6,
                       linestyle=ls, zorder=3.5)
            continue
        ax.annotate(
            "", xy=(ex, ey), xytext=(sx, sy), zorder=3.5,
            arrowprops={"arrowstyle": "-|>,head_length=0.6,head_width=0.3", "color": colour,
                            "lw": 1.8, "ls": ls, "shrinkA": 0, "shrinkB": 2},
        )

    # players
    taker = _find_taker(record)
    for p in record.setup.defenders:
        (x,), (y,) = _axy(frame([p.x, p.y]))
        if p.is_gk:
            ax.scatter(x, y, s=170, marker="s", color=GK_FILL, edgecolor=DEF_EDGE, lw=1.5,
                       zorder=4)
        else:
            ax.scatter(x, y, s=150, color=DEF_FILL, edgecolor=DEF_EDGE, lw=1.6, zorder=4)
        if p.name:
            _label(ax, x, y, p.name, DEF_EDGE)
    gk = record.setup.gk
    if gk is not None:
        (x,), (y,) = _axy(frame([gk.x, gk.y]))
        ax.scatter(x, y, s=190, marker="s", color=GK_FILL, edgecolor=DEF_EDGE, lw=1.6, zorder=4)
        # label on the far-post side of the keeper (attackers crowd the near side)
        (lx,), (ly,) = _axy(frame([gk.x, gk.y + 3.2]))
        _label(ax, lx, ly, gk.name or "GK", DEF_EDGE, dy=-0.9)
    for p in record.setup.attackers:
        (x,), (y,) = _axy(frame([p.x, p.y]))
        if p is taker:
            ax.scatter(x, y, s=420, color=TAKER_RING, alpha=0.9, zorder=4.4)
        ax.scatter(x, y, s=150, color=ARS_RED, edgecolor="white", lw=1.3, zorder=4.5)
        if p.name:
            _label(ax, x, y, p.name + (" (taker)" if p is taker else ""), ARS_RED)
    if taker is None and record.taker:
        (x,), (y,) = _axy(frame(CANONICAL_FLAG))
        ax.scatter(x, y, s=420, color=TAKER_RING, alpha=0.9, zorder=4.4)
        ax.scatter(x, y, s=150, color=ARS_RED, edgecolor="white", lw=1.3, zorder=4.5)
        _label(ax, x, y, f"{record.taker} (taker)", ARS_RED, dy=-4.5)

    # first contact
    fc = record.first_contact
    if fc is not None and fc.x is not None and fc.y is not None:
        (x,), (y,) = _axy(frame([fc.x, fc.y]))
        ax.scatter(x, y, s=420, marker="*", color=CONTACT_COLOUR, edgecolor="black", lw=1.0,
                   zorder=5.5)

    # legend
    handles = [
        Line2D([], [], marker="o", ls="", mfc=ARS_RED, mec="white", ms=9, label="Arsenal"),
        Line2D([], [], marker="o", ls="", mfc=DEF_FILL, mec=DEF_EDGE, ms=9, label="Defender"),
        Line2D([], [], marker="s", ls="", mfc=GK_FILL, mec=DEF_EDGE, ms=9, label="GK"),
        Line2D([], [], marker="o", ls="", mfc=TAKER_RING, mec=TAKER_RING, ms=12, label="Taker"),
    ]
    if fc is not None and fc.x is not None:
        lab = "First contact" + (f": {fc.name}" if fc.name else "") + f" ({fc.team})"
        handles.append(Line2D([], [], marker="*", ls="", mfc=CONTACT_COLOUR, mec="black",
                              ms=14, label=lab))
    if ball_path:
        handles.append(Line2D([], [], color=BALL_PATH_COLOUR, lw=2, ls=(0, (1, 1.5)),
                              label="Ball path"))
    for t, (c, ls) in run_types_seen.items():
        handles.append(Line2D([], [], color=c, lw=2, ls=ls, label=t.replace("_", " ").lower()))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.005), ncol=4,
              fontsize=7.5, frameon=False, handlelength=2.6, columnspacing=1.2)

    # title + caption
    foot = f" ({record.taker_foot}-foot)" if record.taker_foot else ""
    swing = record.observed_swing or record.expected_swing
    title = (f"{record.corner_id}  |  {record.team} v {record.opponent or '?'}"
             + (f"  |  {record.minute}'" if record.minute is not None else ""))
    sub = (f"Taker: {record.taker or '?'}{foot}   Side: {record.side}"
           f"{' (true side)' if true_side else ' (canonical)'}   Delivery: {record.delivery}"
           + (f" [{swing}]" if swing else "")
           + f"   Target: {record.target_zone.value if record.target_zone else '?'}")
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.97)
    fig.text(0.5, 0.915, sub, ha="center", fontsize=9.5)

    d = record.defence
    n_att = len(record.setup.attackers)
    n_def = len(record.setup.defenders) + (record.setup.gk is not None)
    out = record.outcome
    out_s = ", ".join(
        s for s in [
            "shot" if out.shot else ("no shot" if out.shot is False else ""),
            "GOAL" if out.goal else "",
            f"xG {out.xg:.2f}" if out.xg is not None else "",
        ] if s
    )
    cap = (f"Defence: {d.label} (zonal {d.zonal}, man {d.man_markers}, posts {d.post_players})"
           f"   |   attackers {n_att}, defenders {n_def}"
           + (f"   |   {out_s}" if out_s else "")
           + (f"   |   routine {record.routine_id}" if record.routine_id else ""))
    fig.text(0.5, 0.012, cap, ha="center", va="bottom", fontsize=8, color="#333333")
    return fig


def save_corner_plot(record: CornerRecord, path: str | Path, dpi: int = 150, **kwargs) -> Path:
    """Render `record` with `plot_corner(**kwargs)` and save to `path` (png/pdf/svg)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig = plot_corner(record, **kwargs)
    fig.savefig(p, dpi=dpi)
    plt.close(fig)
    return p
