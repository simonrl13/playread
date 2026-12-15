import pytest

from tests import CV_SKIP

pytest.importorskip("supervision", reason=CV_SKIP)

from playread.cv.datasets import ROBOFLOW_PLAYER_DET, remap_label_lines  # noqa: E402
from playread.cv.detector import DET_CLASSES  # noqa: E402

SRC = [
    "ball",
    "ball-in-basket",
    "number",
    "player",
    "player-in-possession",
    "player-jump-shot",
    "player-layup-dunk",
    "player-shot-block",
    "referee",
    "rim",
]


def test_remap_merges_player_actions_and_drops_numbers():
    lines = ["0 .5 .5 .1 .1", "2 .1 .1 .1 .1", "4 .2 .2 .2 .2", "8 .3 .3 .1 .2", "9 .4 .1 .05 .05"]
    out = remap_label_lines(lines, SRC, ROBOFLOW_PLAYER_DET)
    ids = [int(x.split()[0]) for x in out]
    assert ids == [DET_CLASSES.index(c) for c in ("ball", "player", "referee", "rim")]
    assert out[0].endswith(".5 .5 .1 .1")
