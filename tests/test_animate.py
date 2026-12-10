import pytest
from PIL import Image

from playread.court import FIBA
from playread.report.animate import TeamStyle, animate_frames
from tests.test_schema import make_frames


def test_gif_has_one_image_per_kept_frame(tmp_path):
    df = make_frames(n_frames=6)
    out = animate_frames(
        df, FIBA, tmp_path / "a.gif", stride=2, team_styles={"A": TeamStyle("Home", "#000")}
    )
    with Image.open(out) as im:
        assert im.n_frames == 3


def test_unsupported_format(tmp_path):
    with pytest.raises(ValueError, match="unsupported"):
        animate_frames(make_frames(), FIBA, tmp_path / "a.avi")


def test_empty_frame_rejected(tmp_path):
    with pytest.raises(ValueError, match="no frames"):
        animate_frames(make_frames().iloc[0:0], FIBA, tmp_path / "a.gif")
