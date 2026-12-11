"""Synthetic tracks -> CornerRecord -> JSON -> diagram: the stages fit together."""

import matplotlib

matplotlib.use("Agg")

from setpiece.features.build import build_corner_record
from setpiece.schema import CornerRecord
from setpiece.synthetic import make_corner
from setpiece.viz.corner_plot import save_corner_plot


def test_synthetic_corner_round_trip(tmp_path):
    tracks, truth = make_corner("gk_crowd_far_post", side="L", taker_name="Rice", taker_foot="R", seed=3)
    rec = build_corner_record(
        tracks, "2024-11-23_ARS_NFO_01", "2024-11-23_ARS_NFO", side="L", taker_foot="R"
    )
    assert rec.target_zone == truth["target_zone"]
    assert rec.setup.taker_track_id is not None
    assert rec.ball_path and rec.ball_path[0][0] > 100  # starts at the flag
    assert rec.first_contact is not None and rec.first_contact.is_gk is False

    path = tmp_path / "c.json"
    rec.save(path)
    loaded = CornerRecord.load(path)
    assert loaded == rec
    out = save_corner_plot(loaded, tmp_path / "c.png", true_side=True)
    assert out.exists() and out.stat().st_size > 10_000
