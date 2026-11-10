import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.overlap import jaccard, tokenize  # noqa: E402


def test_tokenize_lowercases_splits_and_drops_stopwords():
    assert tokenize("The COVID-19 vaccine is safe.") == ["covid", "19", "vaccine", "safe"]


def test_negations_are_kept():
    assert tokenize("Statins do not reduce risk") == ["statins", "not", "reduce", "risk"]
    assert tokenize("no effect without treatment") == ["no", "effect", "without", "treatment"]
    assert tokenize("It doesn't work") == ["not", "work"]
    assert tokenize("Drugs can’t help") == ["drugs", "cannot", "help"]


def test_jaccard_hand_computed_and_symmetric():
    a, b = "Statins lower cholesterol", "Statins reduce LDL cholesterol"
    # {statins, lower, cholesterol} vs {statins, reduce, ldl, cholesterol}: 2 shared / 5 total
    assert math.isclose(jaccard(a, b), 2 / 5)
    assert jaccard(a, b) == jaccard(b, a)


def test_jaccard_edge_cases():
    assert jaccard("same words", "Same words!") == 1.0
    assert jaccard("", "") == 0.0
    assert jaccard("the of and", "is a") == 0.0  # only stopwords
