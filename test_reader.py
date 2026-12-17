import subprocess
from pathlib import Path

import numpy as np
import pytest

from lipread import save
from reader import REFERENCE, decode, frames, interpolate, read_video, windows


def test_ctc():
    tokens = ["<blank>", "▁YES", "▁NO", "<eos>"]
    assert decode([1, 1, 0, 1, 2, 2, 3], tokens) == "YES YES NO"
    assert decode([2, 2, 1], tokens, previous=2) == "YES"


def test_interpolation():
    points = interpolate([REFERENCE, REFERENCE, None, REFERENCE + 2, REFERENCE])
    np.testing.assert_allclose(points[2], REFERENCE + 1)
    assert interpolate([None] * 25) is None


@pytest.mark.parametrize("size", [0, 1, 500, 501, 950, 951, 1045])
def test_windows_cover_each_frame_once(size):
    samples = [(n, True) for n in range(size)]
    seen = []
    for offset, buf, lo, hi in windows(samples):
        assert len(buf) <= 500
        assert offset + lo == len(seen)
        seen.extend(buf[lo:hi])
    assert seen == samples


def test_cutaways():
    samples = (
        [(0, None)] * 15
        + [(0, True)] * 501
        + [(0, None)] * 7
        + [(0, True)] * 80
        + [(0, None)] * 20
    )
    parts = [(off + lo, off + hi, bool(buf)) for off, buf, lo, hi in windows(samples)]
    assert parts == [
        (0, 15, False),
        (15, 490, True),
        (490, 516, True),
        (516, 523, False),
        (523, 603, True),
        (603, 623, False),
    ]


def test_no_overwrite(tmp_path):
    source = tmp_path / "моя речь.mp4"
    first = save(source, ["one"])
    second = save(source, ["two"])
    assert first.read_text(encoding="utf-8") == "one\n"
    assert second.read_text(encoding="utf-8") == "two\n"


def test_audio_ignored(tmp_path):
    clip = tmp_path / "со звуком.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            "demo.mp4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=500:duration=1",
            "-t",
            "1",
            "-c:v",
            "copy",
            str(clip),
        ],
        check=True,
    )
    expected = list(frames(Path("demo.mp4"), 0, 0.8))
    assert len(expected) == 20
    np.testing.assert_array_equal(expected, list(frames(clip, 0, 0.8)))


def test_no_face(tmp_path):
    clip = tmp_path / "black.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=320x240:d=1:r=25",
            str(clip),
        ],
        check=True,
    )
    assert list(read_video(clip)) == [(0, 1, None)]


def test_silent_speech():
    demo = Path("demo.mp4")
    streams = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
            str(demo),
        ]
    )
    assert streams.split() == [b"video"]
    result = " ".join(t for _, _, t in read_video(demo) if t)
    assert "TEN YEARS AGO" in result
    assert "AMERICAN PEOPLE IN OUR HISTORY" in result


def test_custom_decoder_receives_only_visible_mouths():
    sizes = []

    def record(crops):
        sizes.append(crops.shape)
        return "candidate"

    assert list(read_video(Path("demo.mp4"), duration=2, clip_decoder=record)) == [
        (0, 2, "candidate")
    ]
    assert sizes == [(50, 88, 88)]
