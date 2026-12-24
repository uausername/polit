from polit.transcript import Transcript, Word, words_from_text, words_from_tokens


def test_tokens_become_words_with_timings():
    tokens = ["▁І", "ван", "▁", "був", ",", "▁так"]
    words = words_from_tokens(tokens, [1.0, 1.2, 1.5, 1.6, 1.8, 2.0], 2.5, [0.9, 0.5, 1.0, 0.8, 0.9, 0.7])
    assert words == [Word("Іван", 1.0, 1.5, 0.5), Word("був,", 1.5, 2.0, 0.8), Word("так", 2.0, 2.5, 0.7)]


def test_text_timings_are_spread_over_the_span():
    words = words_from_text("раз два", 10, 18)
    assert [(w.start, w.end) for w in words] == [(10, 14), (14, 18)]


def test_saved_transcript_is_restored(tmp_path):
    original = Transcript("m", [Word("ґава", 0.0, 1.0, 0.9)], 1.0, 0.1, {"terms": 2})
    original.save(tmp_path / "t.json")
    assert Transcript.load(tmp_path / "t.json") == original
