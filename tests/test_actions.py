from pathlib import Path

import pytest
import yaml
from conftest import span
from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.actions.rail_outcome import TransformTarget
from nemoguardrails.rails.llm.options import RailType

from nemoguardrails_redefiner import __main__ as cli
from nemoguardrails_redefiner import mask_text, parse_settings, redefiner_local_detect_pii, redefiner_local_mask_pii

TEXT = "Hi, I am Maria Okafor. Call +1 415 555 0134."


def config(redefiner=None, **rails):
    data = {"models": [], "custom_data": {"redefiner": redefiner or {}}, "rails": rails}
    return RailsConfig.from_content(yaml_content=yaml.safe_dump(data))


# ---------------------------------------------------------------- actions


async def test_detect_blocks_and_metadata_has_no_text(fake):
    fake.spans_by_text[TEXT] = [span(TEXT, "Maria Okafor", "PERSON"), span(TEXT, "+1 415 555 0134", "PHONE")]
    outcome = await redefiner_local_detect_pii("input", TEXT, config())

    assert outcome.is_blocked
    assert outcome.metadata == {"has_pii": True, "entity_types": ["PERSON", "PHONE"], "entity_count": 2}
    assert fake.calls == [{"text": TEXT, "rulebook": None, "threshold": None, "none_bias": None}]


async def test_detect_allows_text_without_pii(fake):
    outcome = await redefiner_local_detect_pii("input", "hello", config())
    assert not outcome.is_blocked and outcome.metadata["entity_count"] == 0


@pytest.mark.parametrize("source, target", [("input", TransformTarget.USER_MESSAGE),
                                            ("output", TransformTarget.BOT_MESSAGE),
                                            ("retrieval", TransformTarget.RELEVANT_CHUNKS)])
async def test_mask_targets_the_source_variable(fake, source, target):
    fake.spans_by_text[TEXT] = [span(TEXT, "Maria Okafor", "PERSON")]
    outcome = await redefiner_local_mask_pii(source, TEXT, config())
    assert outcome.transform_text == {target.value: "Hi, I am [PERSON]. Call +1 415 555 0134."}


async def test_settings_are_passed_to_the_model(fake):
    rulebook = "[TYPE] EMPLOYEE_ID\n[DESCRIPTION] An employee number."
    await redefiner_local_detect_pii("input", TEXT, config({"rulebook": rulebook, "threshold": 0.7, "none_bias": 1.5,
                                                            "model": "some/model", "device": "cpu",
                                                            "max_span_tokens": 64, "revision": "abc"}))
    assert fake.calls == [{"text": TEXT, "rulebook": rulebook, "threshold": 0.7, "none_bias": 1.5}]
    loaded = fake.loaded[0]
    assert (loaded.model, loaded.device, loaded.max_span_tokens, loaded.revision) == ("some/model", "cpu", 64, "abc")


async def test_rulebook_file_is_read_relative_to_the_config_folder(fake, tmp_path):
    (tmp_path / "pii.txt").write_text("[TYPE] PERSON\n", encoding="utf-8")
    data = {"models": [], "custom_data": {"redefiner": {"rulebook": "pii.txt"}}}
    (tmp_path / "config.yml").write_text(yaml.safe_dump(data))
    await redefiner_local_detect_pii("input", TEXT, RailsConfig.from_path(str(tmp_path)))
    assert fake.calls[0]["rulebook"] == "[TYPE] PERSON\n"


@pytest.mark.parametrize("entities, blocked", [(["phone"], True), (["EMAIL"], False), ([], True)])
async def test_entities_filter_decides_per_source(fake, entities, blocked):
    fake.spans_by_text[TEXT] = [span(TEXT, "+1 415 555 0134", "PHONE")]
    cfg = config({"input": {"entities": entities}, "output": {"entities": ["EMAIL"]}})
    assert (await redefiner_local_detect_pii("input", TEXT, cfg)).is_blocked is blocked
    assert not (await redefiner_local_detect_pii("output", TEXT, cfg)).is_blocked


@pytest.mark.parametrize("min_confidence, blocked", [(0.5, True), (0.51, False)])
async def test_min_confidence_boundary(fake, min_confidence, blocked):
    fake.spans_by_text[TEXT] = [span(TEXT, "Maria Okafor", "PERSON", confidence=0.5)]
    outcome = await redefiner_local_detect_pii("input", TEXT, config({"min_confidence": min_confidence}))
    assert outcome.is_blocked is blocked


async def test_unknown_source_and_missing_text_fail(fake):
    with pytest.raises(ValueError, match="not 'tool_call'"):
        await redefiner_local_detect_pii("tool_call", TEXT, config())
    with pytest.raises(TypeError, match="NoneType"):
        await redefiner_local_mask_pii("input", None, config())


async def test_blank_text_is_allowed_without_loading_the_model(fake):
    outcome = await redefiner_local_mask_pii("input", "   ", config())
    assert not outcome.is_transform and fake.loaded == []


async def test_model_without_default_rulebook_needs_one(fake):
    fake.default_rulebook = None
    with pytest.raises(ValueError, match="has no default rulebook"):
        await redefiner_local_detect_pii("input", TEXT, config({"model": "jungroo-ai/redefiner-0.8b"}))


def test_mask_merges_overlaps_keeps_adjacent_spans():
    spans = [{"start": 0, "end": 12, "label": "person"}, {"start": 6, "end": 18, "label": "SURNAME"},
             {"start": 23, "end": 26, "label": "PERSON"}]
    assert mask_text("Maria Okafor Smith and Ann", spans) == "[PERSON] and [PERSON]"
    assert mask_text("AB", [{"start": 0, "end": 1, "label": "X"}, {"start": 1, "end": 2, "label": "Y"}]) == "[X][Y]"


# ---------------------------------------------------------------- settings


@pytest.mark.parametrize("raw", [
    "not a mapping", {"unknown": 1}, {"threshold": 1.5}, {"threshold": True}, {"min_confidence": -0.1},
    {"max_span_tokens": 0}, {"max_span_tokens": 1.5}, {"preload": "yes"}, {"model": ""}, {"device": 1},
    {"rulebook": "   "}, {"rulebook": "missing-file.txt"}, {"input": {"entities": "PERSON"}},
    {"input": {"types": ["PERSON"]}}, {"output": {"entities": [""]}},
    {"none_bias": float("nan")}, {"threshold": float("inf")},
    {"rulebook": "[TYPE] PERSON\nA name.", "input": {"entities": ["E-MAIL"]}},
])
def test_invalid_settings_are_rejected(raw):
    with pytest.raises(ValueError, match="custom_data.redefiner"):
        parse_settings(raw)


def test_entities_must_be_rulebook_types_in_any_case():
    rulebook = "[TYPE] PERSON\nA name.\n\n[TYPE] EMAIL\nAn email."
    s = parse_settings({"rulebook": rulebook, "output": {"entities": ["email"]}})
    assert s.types_for("output") == frozenset({"EMAIL"})


def test_defaults():
    s = parse_settings(None)
    assert (s.model, s.rulebook, s.threshold, s.min_confidence, s.preload) == ("jungroo-ai/redefiner-pii", None, None,
                                                                               0.0, False)
    assert parse_settings({"threshold": 0, "min_confidence": 1}).threshold == 0.0


# ---------------------------------------------------------------- NeMo Guardrails end to end (Colang 1)


def make_config_dir(tmp_path: Path, redefiner: dict, rails: dict, colang: str = "1.0") -> Path:
    cli.init_config(tmp_path, colang)
    data = {"models": [], "custom_data": {"redefiner": redefiner}, "rails": rails}
    if colang == "2.x":
        data["colang_version"] = "2.x"
    (tmp_path / "config.yml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return tmp_path


async def test_llmrails_masks_input_and_blocks_output(fake, tmp_path):
    fake.spans_by_text[TEXT] = [span(TEXT, "Maria Okafor", "PERSON")]
    fake.spans_by_text["Maria will call."] = [span("Maria will call.", "Maria", "PERSON")]
    rails = LLMRails(RailsConfig.from_path(str(make_config_dir(
        tmp_path, {}, {"input": {"flows": ["redefiner local mask pii on input"]},
                       "output": {"flows": ["redefiner local detect pii on output"]}}))))

    result = await rails.check_async([{"role": "user", "content": TEXT}], rail_types=[RailType.INPUT])
    assert (result.status.value, result.content) == ("modified", "Hi, I am [PERSON]. Call +1 415 555 0134.")

    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Maria will call."}]
    result = await rails.check_async(messages, rail_types=[RailType.OUTPUT])
    assert (result.status.value, result.content) == ("blocked", "I'm sorry, I can't respond to that.")


async def test_llmrails_fails_closed_when_the_model_errors(fake, tmp_path):
    def boom(*args, **kwargs):
        raise RuntimeError("model crashed")

    fake.extract = boom
    rails = LLMRails(RailsConfig.from_path(str(make_config_dir(
        tmp_path, {}, {"input": {"flows": ["redefiner local detect pii on input"]}}))))

    result = await rails.check_async([{"role": "user", "content": TEXT}], rail_types=[RailType.INPUT])
    assert result.status.value == "blocked"


# ---------------------------------------------------------------- init command


def test_init_never_overwrites(tmp_path):
    (tmp_path / "config.py").write_text("def init(app):\n    pass\n")
    (tmp_path / "redefiner.co").write_text("# mine\n")
    done = cli.init_config(tmp_path)
    assert (tmp_path / "redefiner.co").read_text() == "# mine\n"
    assert (tmp_path / "config.py").read_text() == "def init(app):\n    pass\n"
    assert "add these lines" in done[1]


def test_init_creates_the_folder(tmp_path):
    cli.init_config(tmp_path / "new" / "config")
    assert sorted(p.name for p in (tmp_path / "new" / "config").iterdir()) == ["config.py", "redefiner.co"]


def test_flow_files_ship_with_the_package():
    v1, v2 = cli.flows("1.0"), cli.flows("2.x")
    for kind in ("detect", "mask"):
        for source in ("input", "output", "retrieval"):
            assert f"define subflow redefiner local {kind} pii on {source}\n" in v1
            assert f"flow redefiner local {kind} pii on {source}\n" in v2
    assert v2.count("  global $") == 6
