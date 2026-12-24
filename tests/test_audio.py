import subprocess

import pytest

from polit import audio
from polit.audio import Span
from polit.errors import PolitError


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    """30 секунд: тон с паузами на 9–10 и 19–20.5 секунде."""
    path = tmp_path_factory.mktemp("audio") / "tone.wav"
    gate = "volume='if(between(t,9,10)+between(t,19,20.5),0,0.5)':eval=frame"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=440:duration=30", "-af", gate, str(path)],
        check=True,
    )
    return path


def test_splits_in_the_middle_of_pauses(recording):
    spans = audio.split_on_pauses(recording, 12)
    assert [round(s.end, 1) for s in spans] == [9.5, 19.8, 30.0]
    assert all(a.end == b.start for a, b in zip(spans, spans[1:], strict=False))


def test_splits_without_pauses_at_the_limit():
    spans = audio.split_points(25, [], 10)
    assert [(s.start, s.end) for s in spans] == [(0, 10), (10, 20), (20, 25)]


def test_cut_is_mono_16k(recording, tmp_path):
    part = audio.cut(recording, tmp_path / "part.flac", Span(5, 8))
    assert audio.duration(part) == pytest.approx(3, abs=0.05)
    probe = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=channels,sample_rate",
        "-of",
        "csv=p=0",
        str(part),
    ]
    assert subprocess.run(probe, capture_output=True, text=True).stdout.strip() == "16000,1"


@pytest.mark.parametrize(("text", "seconds"), [("90", 90), ("1:30", 90), ("1:02:03", 3723)])
def test_time_round_trip(text, seconds):
    assert audio.parse_time(text) == seconds


def test_bad_input_is_explained(tmp_path):
    with pytest.raises(PolitError, match="Пример"):
        audio.parse_time("пів на другу")
    broken = tmp_path / "broken.mp3"
    broken.write_bytes(b"not audio")
    with pytest.raises(PolitError, match="ffprobe"):
        audio.duration(broken)
