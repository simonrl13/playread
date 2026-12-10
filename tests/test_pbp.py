import io

import numpy as np
import pandas as pd
import pytest

from playread.data import pbp

A, B = "1610612761", "1610612766"


def ev(num, clock, msg, team, *, action=0, player="p", made=None, period=1):
    if made is None:
        made = msg in (pbp.MADE_FG,)
    return {
        "game_id": "0021500001",
        "event_num": num,
        "period": period,
        "clock": float(clock),
        "msg_type": msg,
        "action_type": action,
        "team_id": team,
        "player_id": player if team else None,
        "made": made,
        "desc": "",
    }


def split(events):
    return pbp.possessions_from_pbp(pd.DataFrame(events))


def summary(poss):
    return [(p.team, p.start_reason, p.end_reason) for p in poss]


def test_basic_alternation_and_reasons():
    events = [
        ev(0, 720, pbp.PERIOD_START, None),
        ev(1, 700, pbp.MISSED_FG, A),
        ev(2, 699, pbp.REBOUND, B),  # defensive rebound
        ev(3, 690, pbp.MADE_FG, B),
        ev(4, 680, pbp.TURNOVER, A),
        ev(5, 670, pbp.FT, B, action=11, made=True),
        ev(6, 670, pbp.FT, B, action=12, made=True),
        ev(7, 0, pbp.PERIOD_END, None),
    ]
    assert summary(split(events)) == [
        (A, "period_start", "missed_fg"),
        (B, "def_rebound", "made_fg"),
        (A, "made_fg", "turnover"),
        (B, "turnover", "made_ft"),
    ]


def test_offensive_rebound_continues_possession():
    events = [
        ev(1, 700, pbp.MISSED_FG, A),
        ev(2, 699, pbp.REBOUND, A),
        ev(3, 697, pbp.MADE_FG, A),
        ev(4, 680, pbp.MISSED_FG, B),
    ]
    poss = split(events)
    assert len(poss) == 2
    assert [a["event_num"] for a in poss[0].actions] == [1, 2, 3]
    assert poss[0].terminal["event_num"] == 1  # first shot is the terminal action


def test_and_one_stays_in_same_possession():
    events = [
        ev(1, 700, pbp.MADE_FG, A),
        ev(2, 700, pbp.FT, A, action=10, made=True),  # 1 of 1
        ev(3, 690, pbp.MISSED_FG, B),
    ]
    poss = split(events)
    assert summary(poss)[0] == (A, "period_start", "made_ft")
    assert summary(poss)[1][1] == "made_ft"


def test_missed_last_ft_then_defensive_rebound():
    events = [
        ev(1, 700, pbp.FT, A, action=11, made=True),
        ev(2, 700, pbp.FT, A, action=12, made=False),
        ev(3, 700, pbp.REBOUND, B),
        ev(4, 690, pbp.MADE_FG, B),
    ]
    assert summary(split(events)) == [
        (A, "period_start", "missed_ft"),
        (B, "def_rebound", "made_fg"),
    ]


def test_technical_free_throws_ignored():
    events = [
        ev(1, 700, pbp.MISSED_FG, A),
        ev(2, 699, pbp.FT, B, action=16, made=True),  # technical by the other team
        ev(3, 698, pbp.REBOUND, A),
        ev(4, 690, pbp.MADE_FG, A),
    ]
    assert len(split(events)) == 1


def test_events_sorted_by_clock_not_event_number():
    # Real stats.nba.com data: event 2 happened before event 1 (higher clock).
    events = [
        ev(1, 690, pbp.MADE_FG, B),
        ev(2, 700, pbp.MISSED_FG, A),
        ev(3, 699, pbp.REBOUND, B),
    ]
    assert summary(split(events)) == [
        (A, "period_start", "missed_fg"),
        (B, "def_rebound", "made_fg"),
    ]


def test_period_end_closes_last_possession():
    events = [
        ev(1, 5, pbp.MISSED_FG, A),
        ev(2, 3, pbp.REBOUND, B),
        ev(3, 0, pbp.PERIOD_END, None),
    ]
    poss = split(events)
    assert summary(poss)[-1] == (B, "def_rebound", "period_end")
    assert poss[-1].terminal is None


CSV = """GAME_ID,EVENTNUM,EVENTMSGTYPE,EVENTMSGACTIONTYPE,PERIOD,PCTIMESTRING,HOMEDESCRIPTION,\
NEUTRALDESCRIPTION,VISITORDESCRIPTION,PERSON1TYPE,PLAYER1_ID,PLAYER1_TEAM_ID
21500001,1,3,11,1,10:33,MISS Valanciunas Free Throw 1 of 2,,,4,202685,1610612761
21500001,2,4,0,1,10:33,RAPTORS Rebound,,,2,1610612761,
21500001,3,2,1,1,0:05.5,,,MISS Batum 18' Jump Shot,5,201587,1610612766
"""


def test_load_pbp_parses_teams_clock_and_made():
    df = pbp.load_pbp(io.StringIO(CSV))
    assert df["game_id"].iloc[0] == "0021500001"
    assert df["clock"].tolist() == [633.0, 633.0, 5.5]
    assert df["team_id"].tolist() == ["1610612761", "1610612761", "1610612766"]
    assert pd.isna(df["player_id"].iloc[1])  # team rebound
    assert df["made"].tolist() == [False, False, False]


# --- frame alignment on a tiny synthetic tracking table ---------------------------------


def tracking_for_alignment():
    """25 Hz, period 1, clock 701.0 -> 699.0; shooter 's' holds the ball until frame 20
    (release), ball flies, rebounder 'r' stands next to the shooter early (contest) and
    catches the ball at frame 40."""
    rows = []
    for f in range(51):
        gc = 701.0 - f * 0.04
        ball = (0.0, 0.0) if f <= 20 else (2.0, 3.0)  # in flight, away from both players
        if f >= 40:
            ball = (4.0, 0.0)
        s = (0.0, 0.5)
        r = (0.0, -0.8) if f < 30 else (4.0, 0.5)
        for eid, team, (x, y) in (("ball", "ball", ball), ("s", A, s), ("r", B, r)):
            rows.append((f, gc, eid, team, x, y))
    df = pd.DataFrame(rows, columns=["frame", "game_clock", "entity_id", "team_id", "x", "y"])
    df["period"] = 1
    df["z"] = 1.0
    return df


def test_shot_release_and_rebound_after_shot():
    ix = pbp._FrameIndex(tracking_for_alignment())
    shot = ev(1, 700, pbp.MISSED_FG, A, player="s")
    reb = ev(2, 700, pbp.REBOUND, B, player="r")
    release = pbp.event_frame(ix, shot)
    assert release == 20
    # Without the 'after' constraint the contesting rebounder "touches" the ball at frame 0.
    assert pbp.event_frame(ix, reb) == 0
    assert pbp.event_frame(ix, reb, after=release) == 40


def test_at_clock_missing_period_is_nan():
    ix = pbp._FrameIndex(tracking_for_alignment())
    assert np.isnan(ix.at_clock(3, 100.0))


@pytest.mark.parametrize("bad", ["123", "abcdefghij", "../0021500"])
def test_download_pbp_rejects_bad_ids(bad, tmp_path):
    from playread.data.download import download_pbp

    with pytest.raises(ValueError):
        download_pbp(bad, tmp_path)
