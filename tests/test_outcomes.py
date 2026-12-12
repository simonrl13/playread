import pandas as pd
import pytest

from playread.court import NBA
from playread.plays.outcomes import OutcomeConfig, pnr_outcomes, shot_zone
from tests.synthetic import make_tracking, still


@pytest.mark.parametrize(
    ("xy", "zone"),
    [
        ((12.0, 0.3), "rim"),
        ((9.5, 1.0), "paint"),
        ((6.5, 3.0), "midrange"),
        ((12.5, -7.0), "corner3"),
        ((4.0, 1.0), "above_break3"),
    ],
)
def test_shot_zone(xy, zone):
    assert shot_zone(*xy, NBA) == zone


def _scene(attack_side=1):
    offense = {"o0": still(4.0, 0.0), "o1": still(9.5, 1.0), "o2": still(12.5, -7.0)}
    offense |= {"o3": still(2.0, 6.0), "o4": still(2.0, -6.0)}
    defense = {f"d{i}": still(8.0, -2.0 + i) for i in range(5)}
    return make_tracking(offense, defense, lambda t: (4.0, 0.0, 1.0), 8.0, attack_side=attack_side)


def _run(term_frame, term_type, shooter, attack_side=1):
    trk = _scene(attack_side)
    poss = pd.DataFrame(
        {
            "possession_id": [0],
            "terminal_frame": [term_frame],
            "terminal_type": [term_type],
            "terminal_player_id": [shooter],
            "attack_side": [attack_side],
        }
    )
    pnr = pd.DataFrame({"possession_id": [0], "frame": [25], "screenee_id": ["o0"],
                        "screener_id": ["o1"]})  # fmt: skip
    return pnr_outcomes(pnr, poss, trk, NBA, OutcomeConfig()).iloc[0]


def test_outcome_by_shooter():
    assert _run(75, "fga", "o0").outcome == "bh_shot"
    r = _run(75, "fga", "o1")
    assert (r.outcome, r.outcome_zone) == ("roll_pop_finish", "paint")
    r = _run(75, "fga", "o2", attack_side=-1)  # zone is judged in normalized coordinates
    assert (r.outcome, r.outcome_zone) == ("pass_shot", "corner3")


def test_outcome_turnover_reset_second_chance():
    assert _run(75, "turnover", "o0").outcome == "turnover"
    assert _run(25 + 7 * 25, "fga", "o0").outcome == "reset"  # 7 s after the screen
    assert _run(10, "fga", "o0").outcome == "unknown"  # first action before the PnR
