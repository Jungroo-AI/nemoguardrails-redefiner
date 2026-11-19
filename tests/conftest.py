import pytest

from nemoguardrails_redefiner import actions


class FakeTagger:
    """Stands in for redefiner.Tagger: fixed spans per text; records each extract() call."""

    def __init__(self, spans_by_text, default_rulebook="[TYPE] PERSON"):
        self.spans_by_text = spans_by_text
        self.default_rulebook = default_rulebook
        self.calls = []

    def extract(self, texts, rulebook=None, threshold=None, none_bias=None, batch_size=16):
        self.calls.append({"text": texts, "rulebook": rulebook, "threshold": threshold, "none_bias": none_bias})
        return list(self.spans_by_text.get(texts, []))


def span(text, sub, label, confidence=0.99):
    start = text.index(sub)
    return {"start": start, "end": start + len(sub), "text": sub, "label": label, "confidence": confidence}


@pytest.fixture
def fake(monkeypatch):
    """Replace model loading with a FakeTagger; tests fill `fake.spans_by_text` and read `fake.calls`."""
    tagger = FakeTagger({})
    loaded = []

    def fake_shared(settings):
        loaded.append(settings)
        return actions._SharedTagger(tagger)

    monkeypatch.setattr(actions, "shared_tagger", fake_shared)
    tagger.loaded = loaded
    return tagger
