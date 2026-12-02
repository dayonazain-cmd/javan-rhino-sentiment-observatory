import pandas as pd

from sentimen.preprocessing import clean_text, count_emoji, guess_language


def test_clean_text_basic():
    assert clean_text("Yg bener, GAK setuju!! https://x.com") == "yang bener tidak setuju"


def test_clean_text_handles_nan_and_html():
    assert clean_text(float("nan")) == ""
    assert clean_text("a &amp; b <br>c") == "a b c"


def test_emoji_only_becomes_empty():
    assert clean_text("🙏🙏🙏") == ""
    assert count_emoji("🙏🙏🙏") == 3


def test_guess_language():
    assert guess_language("badak jawa harus dilindungi dan tidak dipindah") == "id"
    assert guess_language("the rhino should not be moved and this is bad") == "en"
    assert guess_language("") == "unk"
