import pytest

from polit.evaluation.normalize import tokenize, words


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("П’ятниця", "п'ятниця"),
        ("пʼять", "п`ять"),
        ("за́мок", "замок"),
        ("будь-який", "будь який"),
        ("21 хлопець", "двадцять один хлопець"),
        ("Bін", "він"),  # первая буква латинская
        ("— Добре, — мовив він.", "Добре мовив він"),
        ("и\u0306", "й"),  # й, записанное двумя знаками
    ],
)
def test_same_speech_is_equal(left, right):
    assert words(left) == words(right)


@pytest.mark.parametrize(("left", "right"), [("ґанок", "ганок"), ("кит", "кіт"), ("її", "її-бо")])
def test_real_differences_remain(left, right):
    assert words(left) != words(right)


def test_marks_belong_to_previous_word():
    tokens = tokenize("— Іди, — сказав він… Тихо!")
    assert [(t.norm, set(t.marks)) for t in tokens] == [
        ("іди", {",", "—"}),
        ("сказав", set()),
        ("він", {"…"}),
        ("тихо", {"!"}),
    ]
