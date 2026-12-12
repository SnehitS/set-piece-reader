import numpy as np
import pytest

from setpiece.features.zones import Zone, zone_of
from setpiece.pitch import from_canonical, normalise_direction, side_from_flag, to_canonical
from setpiece.schema import CornerRecord
from setpiece.scope import OutOfScopeError, is_in_scope, opponent_of, season_of
from datetime import date


def test_normalise_direction_rotates_when_attacking_left():
    pts = np.array([[0.0, 0.0], [10.0, 20.0]])
    out = normalise_direction(pts, attacking_right=False)
    assert np.allclose(out, [[105, 68], [95, 48]])
    assert np.allclose(normalise_direction(pts, True), pts)


def test_side_and_canonical_roundtrip():
    assert side_from_flag((105, 68)) == "L"
    assert side_from_flag((105, 0)) == "R"
    p = np.array([100.0, 60.0])
    c = to_canonical(p, "L")
    assert np.allclose(c, [100, 8])
    assert np.allclose(from_canonical(c, "L"), p)
    assert np.allclose(to_canonical(p, "R"), p)


@pytest.mark.parametrize(
    "xy,zone",
    [
        ((103, 28), Zone.NEAR_POST),
        ((103, 34), Zone.GK_AREA),
        ((103, 40), Zone.FAR_POST),
        ((96, 34), Zone.PEN_SPOT),
        ((91, 34), Zone.PEN_SPOT),
        ((91, 20), Zone.NEAR_POST),
        ((91, 50), Zone.FAR_POST),
        ((100, 5), Zone.SHORT),
        ((95, 60), Zone.BEYOND_FAR),
        ((82, 34), Zone.EDGE_BOX),
        ((50, 34), Zone.OTHER),
    ],
)
def test_zone_grid(xy, zone):
    assert zone_of(*xy) == zone


def test_scope():
    assert is_in_scope("2024-09-15_TOT_ARS")
    assert not is_in_scope("2019-11-30_ARS_BHA")  # Ljungberg/Emery era
    assert not is_in_scope("2024-09-15_TOT_CHE")
    assert opponent_of("2024-09-15_TOT_ARS") == "TOT"
    assert season_of(date(2024, 9, 1)) == "2024/25"
    assert season_of(date(2025, 3, 1)) == "2024/25"


def test_corner_record_scope_and_derived_fields(tmp_path):
    rec = CornerRecord(corner_id="2020-01-01_ARS_MUN_01", match_id="2020-01-01_ARS_MUN", side="L")
    assert rec.season == "2019/20"
    assert rec.jover_era is False
    rec.save(tmp_path / "c.json")
    assert CornerRecord.load(tmp_path / "c.json") == rec
    with pytest.raises((OutOfScopeError, ValueError)):
        CornerRecord(corner_id="2019-05-01_ARS_X_01", match_id="2019-05-01_ARS_BHA", side="L")


def test_real_and_synthetic_never_mix():
    from setpiece.schema import check_sources

    real = CornerRecord(corner_id="2024-01-01_ARS_LIV_01", match_id="2024-01-01_ARS_LIV", side="R")
    syn = real.model_copy(update={"corner_id": "2024-01-01_ARS_LIV_02", "source": "synthetic"})
    assert check_sources([real]) == "real"
    assert check_sources([syn]) == "synthetic"
    with pytest.raises(ValueError, match="mix"):
        check_sources([real, syn])
