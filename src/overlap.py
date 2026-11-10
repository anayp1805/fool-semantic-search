"""Word overlap between a claim and its edited version. Used by the Attack 1 filter and the analysis.

Tokenization (one definition for the whole project):
  1. lowercase; expand "n't" to " not" ("can't" -> "cannot", "won't" -> "will not")
  2. word tokens = runs of [a-z0-9] (punctuation and hyphens split words: "COVID-19" -> "covid", "19")
  3. drop stopwords = NLTK's English list MINUS negations and direction/quantity words, which carry
     meaning in scientific claims and so count as content words
The NLTK list is copied here so results do not change with a library version.
"""
import re

# NLTK stopwords corpus, english file, copied verbatim (198 words). Source:
# https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/stopwords.zip
# sha256 of stopwords/english: f6d005956f407dbc6ea32e5ff0c7e8e6f71488d3239b9023efdc7fc139d6375b
NLTK_ENGLISH = frozenset("""
a about above after again against ain all am an and any are aren aren't as at be because been before
being below between both but by can couldn couldn't d did didn didn't do does doesn doesn't doing don
don't down during each few for from further had hadn hadn't has hasn hasn't have haven haven't having
he he'd he'll her here hers herself he's him himself his how i i'd if i'll i'm in into is isn isn't it
it'd it'll it's its itself i've just ll m ma me mightn mightn't more most mustn mustn't my myself
needn needn't no nor not now o of off on once only or other our ours ourselves out over own re s same
shan shan't she she'd she'll she's should shouldn shouldn't should've so some such t than that
that'll the their theirs them themselves then there these they they'd they'll they're they've this
those through to too under until up ve very was wasn wasn't we we'd we'll we're were weren weren't
we've what when where which while who whom why will with won won't wouldn wouldn't y you you'd you'll
your you're yours yourself yourselves you've
""".split())

# Negations: flip the meaning of a claim.
NEGATIONS = frozenset({"not", "no", "nor", "never", "without", "none", "neither", "cannot"})

# Direction, comparison, quantity and order: "more" vs "fewer", "all" vs "some", "before" vs "after".
MEANING_WORDS = frozenset({
    "more", "most", "few", "all", "any", "some", "each", "both", "only",
    "up", "down", "above", "below", "over", "under", "before", "after", "against",
})

STOPWORDS = NLTK_ENGLISH - NEGATIONS - MEANING_WORDS

_WORD = re.compile(r"[a-z0-9]+")
_NT = re.compile(r"n't\b")


def tokenize(text):
    """Lowercased word tokens with stopwords removed; negations and meaning words kept."""
    text = text.lower().replace("’", "'").replace("can't", "cannot").replace("won't", "will not")
    text = _NT.sub(" not", text)
    return [t for t in _WORD.findall(text) if t not in STOPWORDS]


def jaccard(a, b):
    """Token-set Jaccard similarity of two strings: |A & B| / |A | B|. Both empty -> 0.0."""
    sa, sb = set(tokenize(a)), set(tokenize(b))
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0
