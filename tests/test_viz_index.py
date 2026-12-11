import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from setpiece.cli import main
from setpiece.features.zones import Zone
from setpiece.ingest.index import (
    INDEX_COLUMNS,
    load_index,
    parse_video_time,
    write_template,
)
from setpiece.schema import (
    BALL_TRACK_ID,
    FPS,
    TRACK_COLUMNS,
    Contact,
    CornerRecord,
    DefenceScheme,
    PlayerPos,
    Run,
    Setup,
)
from setpiece.scope import OutOfScopeError
from setpiece.viz.corner_plot import plot_corner, save_corner_plot
from setpiece.viz.radar import animate_tracks, plot_frame

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "data" / "meta" / "corners_index.example.csv"

ROW = {
    "match_id": "2024-11-23_ARS_NFO",
    "corner_no": "1",
    "half": "1",
    "video_time": "14:32",
    "video_file": "m.mp4",
    "side": "L",
    "taker": "Rice",
    "taker_foot": "R",
    "minute": "12",
    "notes": "",
}


def _write_index(path: Path, rows: list[dict]) -> Path:
    pd.DataFrame(rows, columns=INDEX_COLUMNS).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------- index


@pytest.mark.parametrize(
    "s,secs",
    [("14:32", 872.0), ("0:05", 5.0), ("1:02:18", 3738.0), ("45:01.5", 2701.5), ("90:30", 5430.0)],
)
def test_parse_video_time(s, secs):
    assert parse_video_time(s) == pytest.approx(secs)


@pytest.mark.parametrize("s", ["", "1432", "12:75", "1:61:00", "ab:cd"])
def test_parse_video_time_rejects(s):
    with pytest.raises(ValueError):
        parse_video_time(s)


def test_load_index_builds_ids_and_seconds(tmp_path):
    rows = [ROW, {**ROW, "corner_no": "2", "video_time": "1:02:18", "side": "R",
                  "taker": "Saka", "taker_foot": "L", "minute": ""}]
    df = load_index(_write_index(tmp_path / "i.csv", rows))
    assert df["corner_id"].tolist() == ["2024-11-23_ARS_NFO_01", "2024-11-23_ARS_NFO_02"]
    assert df["video_time_s"].tolist() == [872.0, 3738.0]
    assert df["season"].tolist() == ["2024/25"] * 2
    assert df["jover_era"].all()
    assert df["minute"].isna().tolist() == [False, True]


def test_load_index_rejects_out_of_scope_and_lists_rows(tmp_path):
    rows = [
        ROW,
        {**ROW, "match_id": "2019-11-30_ARS_BHA"},  # pre-Arteta
        {**ROW, "match_id": "2024-11-23_TOT_MCI"},  # not Arsenal
    ]
    with pytest.raises(OutOfScopeError) as e:
        load_index(_write_index(tmp_path / "i.csv", rows))
    msg = str(e.value)
    assert "2019-11-30_ARS_BHA" in msg and "2024-11-23_TOT_MCI" in msg
    assert "row 3" in msg and "row 4" in msg
    assert "2024-11-23_ARS_NFO" not in msg


@pytest.mark.parametrize(
    "bad",
    [{"side": "X"}, {"taker_foot": "B"}, {"half": "5"}, {"video_time": "nope"},
     {"corner_no": ""}, {"match_id": "ARS_v_NFO"}],
)
def test_load_index_rejects_malformed(tmp_path, bad):
    with pytest.raises(ValueError):
        load_index(_write_index(tmp_path / "i.csv", [{**ROW, **bad}]))


def test_load_index_rejects_duplicates_and_missing_columns(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        load_index(_write_index(tmp_path / "d.csv", [ROW, ROW]))
    pd.DataFrame([{"match_id": ROW["match_id"]}]).to_csv(tmp_path / "m.csv", index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_index(tmp_path / "m.csv")


def test_write_template_header_only(tmp_path):
    p = write_template(tmp_path / "meta" / "corners_index.csv")
    assert p.read_text().strip() == ",".join(INDEX_COLUMNS)
    assert len(load_index(p)) == 0
    with pytest.raises(FileExistsError):
        write_template(p)


def test_example_index_is_valid_and_marked():
    df = load_index(EXAMPLE)
    assert len(df) == 3
    assert df["notes"].str.startswith("EXAMPLE - replace").all()


# ---------------------------------------------------------------- corner plot


def _record(**kw) -> CornerRecord:
    base = {
        "corner_id": "2024-11-23_ARS_NFO_01", "match_id": "2024-11-23_ARS_NFO", "opponent": "NFO",
        "minute": 12, "side": "L", "taker": "Rice", "taker_foot": "R", "expected_swing": "in",
        "delivery": "INSWING",
        "setup": Setup(
            attackers=[
                PlayerPos(name="Rice", team="att", x=105.0, y=0.5),
                PlayerPos(name="Gabriel", team="att", x=94.5, y=38.0),
                PlayerPos(name="White", team="att", x=103.8, y=33.5),
                PlayerPos(team="att", x=84.0, y=30.0),
            ],
            defenders=[PlayerPos(team="def", x=99.5, y=y) for y in (29.0, 32.5, 36.0)],
            gk=PlayerPos(name="Sels", team="def", is_gk=True, x=104.0, y=35.0),
        ),
        "runs": [
            Run(name="Gabriel", type="FAR_POST_RUN", start=(94.5, 38.0), end=(101.0, 37.0)),
            Run(name="White", type="GK_SCREEN", start=(103.8, 33.5), end=(103.8, 33.5)),
            Run(type="SOMETHING_NEW", start=(84.0, 30.0), end=(86.0, 34.0)),
        ],
        "defence": DefenceScheme(zonal=3, man_markers=1, post_players=0, label="mixed"),
        "target_zone": Zone.GK_AREA,
        "first_contact": Contact(team="att", name="Gabriel", x=101.0, y=37.0),
    }
    base.update(kw)
    return CornerRecord(**base)


@pytest.mark.parametrize("true_side", [False, True])
def test_corner_plot_renders_png(tmp_path, true_side):
    rec = _record()
    fig = plot_corner(rec, true_side=true_side, ball_path=[(105, 0), (103, 15), (101, 37)])
    assert isinstance(fig, Figure)
    texts = " ".join(t.get_text() for t in fig.texts)
    assert rec.corner_id in fig._suptitle.get_text()
    assert "Rice" in texts and "INSWING" in texts and "GK_AREA" in texts and "mixed" in texts
    p = save_corner_plot(rec, tmp_path / "c.png", true_side=true_side)
    assert p.exists() and p.read_bytes()[:4] == b"\x89PNG"


def test_corner_plot_true_side_mirrors_points():
    rec = _record(side="L")
    # canonical: taker flag at pitch y=0 -> axes x≈0.5; true side L: y=67.5
    def taker_x(fig):
        ax = fig.axes[0]
        xs = [o[0] for c in ax.collections for o in np.atleast_2d(c.get_offsets())
              if len(o) == 2 and abs(o[1] - 105.0) < 1e-6]
        return xs

    assert any(abs(x - 0.5) < 1e-6 for x in taker_x(plot_corner(rec)))
    assert any(abs(x - 67.5) < 1e-6 for x in taker_x(plot_corner(rec, true_side=True)))


def test_corner_plot_minimal_record(tmp_path):
    rec = CornerRecord(corner_id="2025-01-15_ARS_TOT_04", match_id="2025-01-15_ARS_TOT", side="R")
    save_corner_plot(rec, tmp_path / "min.png")
    assert (tmp_path / "min.png").exists()


# ---------------------------------------------------------------- radar


def make_tracks(n_frames: int = 6, t0: float = -0.08) -> pd.DataFrame:
    """Tiny synthetic tracks table: 3 attackers, 2 defenders, GK, ball flying to goal."""
    rows = []
    players = [
        (1, "player", "att", "Gabriel", (94.0, 38.0), (101.0, 37.0)),
        (2, "player", "att", "Saliba", (93.0, 33.0), (100.0, 34.5)),
        (3, "player", "att", "Rice", (104.5, 0.8), (103.0, 2.0)),
        (4, "player", "def", "", (99.5, 32.0), (99.5, 33.0)),
        (5, "player", "def", "", (99.5, 36.0), (99.8, 36.5)),
        (6, "goalkeeper", "def", "Sels", (104.0, 35.0), (103.0, 36.0)),
    ]
    for i in range(n_frames):
        a = i / max(n_frames - 1, 1)
        t = t0 + i / FPS
        for tid, kind, team, name, s, e in players:
            x, y = (1 - a) * np.array(s) + a * np.array(e)
            rows.append((i, t, tid, kind, team, name, x, y))
        bx, by = (105.0, 0.0) if t <= 0 else ((1 - a) * 105 + a * 101, a * 37.0)
        rows.append((i, t, BALL_TRACK_ID, "ball", "ball", "", bx, by))
    # one invisible object
    rows.append((0, t0, 7, "player", "unknown", "", np.nan, np.nan))
    return pd.DataFrame(rows, columns=TRACK_COLUMNS)


def test_plot_frame_static(tmp_path):
    tr = make_tracks()
    fig = plot_frame(tr, t=0.05, title="test")
    assert isinstance(fig, Figure)
    labels = [t.get_text() for t in fig.axes[0].texts]
    assert any(s.startswith("t = +0.04") for s in labels)
    assert "Gabriel" in labels
    fig.savefig(tmp_path / "frame.png")


def test_animate_tracks_gif(tmp_path):
    out = animate_tracks(make_tracks(4), tmp_path / "radar.gif", fps=10, dpi=40)
    assert out.suffix == ".gif" and out.exists()
    from PIL import Image

    with Image.open(out) as im:
        assert im.n_frames == 4


def test_animate_unknown_suffix_falls_back_to_gif(tmp_path):
    out = animate_tracks(make_tracks(2), tmp_path / "radar.avi", dpi=30)
    assert out.suffix == ".gif" and out.exists()


# ---------------------------------------------------------------- CLI


def test_cli_index_template_and_check(tmp_path, capsys):
    p = tmp_path / "corners_index.csv"
    assert main(["index-template", str(p)]) == 0
    assert main(["check-index", str(p)]) == 0
    assert main(["check-index", str(EXAMPLE)]) == 0
    assert "3 corners" in capsys.readouterr().out
    bad = _write_index(tmp_path / "bad.csv", [{**ROW, "match_id": "2018-05-13_HUD_ARS"}])
    assert main(["check-index", str(bad)]) == 2
    bad2 = _write_index(tmp_path / "bad2.csv", [{**ROW, "side": "Q"}])
    assert main(["check-index", str(bad2)]) == 1


def test_cli_plot_and_animate(tmp_path):
    rec = _record()
    rec.save(tmp_path / "rec.json")
    assert main(["plot-corner", str(tmp_path / "rec.json"), str(tmp_path / "c.png"),
                 "--true-side"]) == 0
    assert (tmp_path / "c.png").exists()
    make_tracks(3).to_parquet(tmp_path / "tr.parquet")
    assert main(["animate", str(tmp_path / "tr.parquet"), str(tmp_path / "r.gif"),
                 "--fps", "5"]) == 0
    assert (tmp_path / "r.gif").exists()


def test_cli_module_runs_as_script(tmp_path):
    import os
    import subprocess
    import sys

    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    r = subprocess.run([sys.executable, "-m", "setpiece.cli", "check-index", str(EXAMPLE)],
                       check=False, capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert "OK: 3 corners" in r.stdout
