import pytest

from polit.evaluation import lexicon
from polit.evaluation.metrics import evaluate, names
from polit.evaluation.normalize import tokenize

# М. Коцюбинский, «Тіні забутих предків» (1911), общественное достояние.
TEXT = "Іван був дев'ятнадцятою дитиною в гуцульській родині Палійчуків. Двадцятою і останньою була Анничка."


def test_perfect_transcript():
    r = evaluate(TEXT, TEXT.lower().replace("'", "’"))
    assert (r.wer, r.cer, r.punctuation_f1) == (0, 0, 1)
    assert r.names_correct == r.names_total == 2


def test_counts_each_kind_of_error():
    heard = (
        "Іван був дев'ятнадцятою дитиною в гуцульській родині Полячуків двадцятою останньою була ж Анничка."
    )
    r = evaluate(TEXT, heard)
    assert (r.substitutions, r.deletions, r.insertions) == (1, 1, 1)
    assert r.wer == pytest.approx(3 / 13)
    assert (r.names_correct, r.names_total) == (1, 2)
    assert r.top_errors == [("палійчуків", "полячуків", 1)]


def test_invented_and_skipped_runs():
    invented = evaluate(TEXT, TEXT + " Дякую за перегляд, підписуйтесь на наш канал.")
    assert invented.invented_words == 7
    skipped = evaluate(TEXT, "Двадцятою і останньою була Анничка.")
    assert skipped.skipped_words == 8


def test_interval_surrounds_the_estimate():
    reference = " ".join(["слово"] * 800)
    heard = " ".join("слово" if i % 10 else "інше" for i in range(800))
    r = evaluate(reference, heard)
    assert r.wer == pytest.approx(0.1)
    assert r.wer_low <= r.wer <= r.wer_high


def test_empty_answer_is_all_errors():
    assert evaluate(TEXT, "").wer == 1


def test_names_skip_sentence_and_speech_starts():
    tokens = tokenize("Прийшов Іван. Марічка мовчала. — Іди, — мовив він.")
    assert [t.raw for t, n in zip(tokens, names(tokens), strict=True) if n] == ["Іван"]


def test_lexicon_knows_old_words_and_spots_nonsense():
    assert all(map(lexicon.is_known, ["ґазда", "либонь", "отсе", "легіт", "п'ятниця"]))
    assert not lexicon.is_known("собакаа")
    assert lexicon.is_rare("легіт")
    assert not lexicon.is_rare("хутір")
    assert lexicon.has_foreign_letters("это")
