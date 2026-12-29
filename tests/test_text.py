from arqa.text import exact_match, f1_score, normalize, normalize_answer


def test_normalize_unifies_letters_and_strips_diacritics():
    assert normalize("إِسْلامٌ") == "اسلام"
    assert normalize("مدرسة على") == "مدرسه علي"


def test_answer_normalisation_drops_article_and_punctuation():
    assert normalize_answer("القاهرة،") == normalize_answer("قاهرة")
    assert exact_match("في القاهرة.", "في القاهره")


def test_f1_partial_overlap():
    assert f1_score("عام 1908 م", "عام 1908") == 0.8
    assert f1_score("", "x") == 0.0
