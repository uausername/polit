"""Сквозной сценарий с подставными моделями: try → score → use."""

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polit import asr, trial
from polit.asr.registry import Spec
from polit.audio import Span
from polit.cli import app
from polit.transcript import Transcript, words_from_text

BOOK = (
    "Іван був дев'ятнадцятою дитиною в гуцульській родині Палійчуків. Двадцятою і останньою була Анничка. "
    "Не знати, чи то вічний шум Черемоша і скарги гірських потоків, що сповняли самотню хату на високій "
    "кичері, чи сум чорних смерекових лісів лякав дитину, тільки Іван все плакав, кричав по ночах, погано "
    "ріс і дивився на неню таким глибоким, старече розумним зором, що мати в тривозі одвертала од нього очі."
)


class Fake:
    calls: list[tuple[str, tuple[str, ...]]] = []

    def __init__(self, key: str, answer: str) -> None:
        self.key, self.answer = key, answer

    def transcribe(self, path: Path, language: str, terms: list[str]) -> Transcript:
        Fake.calls.append((self.key, tuple(terms)))
        if self.key == "broken":
            raise RuntimeError("веса не загрузились")
        text = self.answer if terms else self.answer.replace("Черемоша", "чи ремоша")
        return Transcript(self.key, words_from_text(text, 0, 20), 20.0, 2.0)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    answers = {
        "good": BOOK,
        "bad": BOOK.replace("неню", "<b>няню</b>").replace("кичері", "печері"),
        "broken": "",
    }
    specs = {
        key: Spec(key=key, title=key.title(), adapter="", model="", licence="", accepts_terms=key == "good")
        for key in answers
    }
    monkeypatch.setattr(asr.registry, "MODELS", specs)
    monkeypatch.setattr(asr, "MODELS", specs)
    monkeypatch.setattr(Spec, "problem", lambda self: None)
    monkeypatch.setattr(Spec, "load", lambda self: Fake(self.key, answers[self.key]))
    monkeypatch.setenv("POLIT_HOME", str(tmp_path / "data"))
    Fake.calls = []
    recording = tmp_path / "Тіні.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=20", str(recording)], check=True
    )
    (tmp_path / "book.txt").write_text("Передмова видавця. " * 30 + BOOK + " Інший розділ." * 30, "utf-8")
    (tmp_path / "terms.txt").write_text("Черемош\n\nПалійчук\nЧеремош\n", "utf-8")
    return tmp_path


def polit(*args) -> str:
    result = CliRunner().invoke(app, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    return result.output


def test_whole_scenario(workspace):
    out = polit("try", workspace / "Тіні.wav", "--terms", workspace / "terms.txt")
    assert "Пропускаю Broken" in out
    folder = next((workspace / "data" / "trials").iterdir())
    page = (folder / "compare.html").read_text("utf-8")
    assert "Good" not in page and "good" not in page  # сравнение слепое
    assert "&lt;b&gt;" in page and "<b>няню" not in page  # ответ модели не исполняется как разметка
    assert ("good", ("Черемош", "Палійчук")) in Fake.calls

    table = polit("score", workspace / "book.txt", "--errors")
    rows = [line.split("|")[1].strip() for line in table.splitlines() if line.startswith("| ")][1:]
    assert rows == ["good+terms", "good", "bad"]
    assert "0,0%" in table and "неню → няню" not in table.split("bad:")[0]

    letters = json.loads((folder / "trial.json").read_text("utf-8"))["letters"]
    assert "Good со словарём" in polit("use", letters["good+terms"].lower())
    assert json.loads((workspace / "data" / "config.json").read_text("utf-8"))["model"] == "good+terms"


def test_second_run_uses_saved_answers_and_letters(workspace):
    polit("try", workspace / "Тіні.wav", "-m", "good")
    folder = next((workspace / "data" / "trials").iterdir())
    before = json.loads((folder / "trial.json").read_text("utf-8"))["letters"]
    Fake.calls = []
    polit("try", workspace / "Тіні.wav", "-m", "good", "-m", "bad")
    after = json.loads((folder / "trial.json").read_text("utf-8"))["letters"]
    assert Fake.calls == [("bad", ())]
    assert after["good"] == before["good"] and len(set(after.values())) == 2


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["try", "немає.mp3"], "Файл не найден"),
        (["score", "book.txt"], "Сначала запустите пробу"),
        (["use", "невідома"], "Сначала запустите пробу"),
    ],
)
def test_mistakes_are_explained(workspace, args, message):
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert message in result.output


def test_other_translation_is_rejected(workspace):
    polit("try", workspace / "Тіні.wav", "-m", "good")
    other = workspace / "other.txt"
    other.write_text("Геть інший переклад, де майже нічого не збігається з почутим. " * 20, "utf-8")
    result = CliRunner().invoke(app, ["score", str(other)])
    assert result.exit_code == 1 and "тот же перевод" in result.output


def test_clip_parsing_and_defaults():
    assert trial.parse_clip("1:00+0:30", 600) == Span(60, 90)
    assert [round(c.start) for c in trial.default_clips(36_000)] == [8910, 17910, 26910]
    assert trial.default_clips(100) == [Span(0.0, 100)]
