"""Word overlap between a claim and its edited version. Used by the Attack 1 filter and the analysis.

Tokenization (one definition for the whole project):
  1. lowercase; expand "n't" to " not" ("can't" -> "cannot", "won't" -> "will not")
  2. word tokens = runs of [a-z0-9] (punctuation and hyphens split words: "COVID-19" -> "covid", "19")
  3. drop the fixed STOPWORDS list below, but KEEP negation words (NEGATIONS), since they carry meaning
The lists are written out here so results do not change with a library version.
"""
import re

NEGATIONS = frozenset({"not", "no", "nor", "never", "without", "none", "neither", "cannot"})

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more most
my myself of off on once only or other our ours ourselves out over own same she should so some such
than that the their theirs them themselves then there these they this those through to too under
until up very was we were what when where which while who whom why will with would you your yours
yourself yourselves s t d ll m re ve
""".split()) - NEGATIONS

_WORD = re.compile(r"[a-z0-9]+")
_NT = re.compile(r"n['’]t\b")


def tokenize(text):
    """Lowercased word tokens with stopwords removed and negations kept."""
    text = text.lower().replace("’", "'").replace("can't", "cannot").replace("won't", "will not")
    text = _NT.sub(" not", text)
    return [t for t in _WORD.findall(text) if t not in STOPWORDS]


def jaccard(a, b):
    """Token-set Jaccard similarity of two strings: |A & B| / |A | B|. Both empty -> 0.0."""
    sa, sb = set(tokenize(a)), set(tokenize(b))
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0
