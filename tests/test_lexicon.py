import pytest

from sentimen.lexicon import prelabel


@pytest.mark.parametrize("teks,expected", [
    ("Semoga badak jawa selamat, kita harus lindungi", "Positif"),
    ("Tidak bagus kalau dipindahkan", "Negatif"),
    ("Mantap banget pemerintah, demi tambang", "Negatif"),
    ("Ini asuransi apa ya?", "Netral"),
    ("Badak jawa ada di ujung kulon", "Netral"),
])
def test_prelabel_examples(teks, expected):
    assert prelabel(teks) == expected
