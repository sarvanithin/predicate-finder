import json
from pathlib import Path

from predicate_finder.text import normalize, stem, tokenize

FIXTURE = Path(__file__).parent / "fixtures" / "tokens.json"


def test_golden_vectors_shared_with_typescript():
    for case in json.loads(FIXTURE.read_text()):
        assert normalize(case["text"]) == case["normalized"]
        assert tokenize(case["text"]) == case["tokens"]


def test_stem_folds_plurals_but_not_ss_us_is():
    assert stem("catheters") == "catheter"
    assert stem("assemblies") == "assembly"
    assert stem("glass") == "glass"
    assert stem("stimulus") == "stimulus"
    assert stem("analysis") == "analysis"


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("System, X-Ray, for the Diagnostic use") == ["x", "ray", "diagnostic"]
    assert tokenize("") == []
