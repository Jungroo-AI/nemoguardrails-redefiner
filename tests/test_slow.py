"""End to end on the real model (about 0.8 GB, downloaded once): `pytest -m slow`."""

import pytest
import yaml
from nemoguardrails import Guardrails, LLMRails, RailsConfig
from nemoguardrails.rails.llm.options import RailType

from nemoguardrails_redefiner import __main__ as cli

pytestmark = pytest.mark.slow

TEXT = "Hi, I am Maria Okafor. Email me at maria.okafor@acme.com or call +1 415 555 0134."
MASKED = "Hi, I am [PERSON]. Email me at [EMAIL] or call [PHONE]."


def write(tmp_path, data, colang="1.0", main_co=None):
    cli.init_config(tmp_path, colang)
    (tmp_path / "config.yml").write_text(yaml.safe_dump(data), encoding="utf-8")
    if main_co:
        (tmp_path / "main.co").write_text(main_co, encoding="utf-8")
    return RailsConfig.from_path(str(tmp_path))


async def test_guardrails_masks_input_with_the_pii_rulebook(tmp_path):
    config = write(tmp_path, {"models": [], "rails": {"input": {"flows": ["redefiner local mask pii on input"]}}})
    result = await Guardrails(config).check_async([{"role": "user", "content": TEXT}], rail_types=[RailType.INPUT])
    assert (result.status.value, result.content) == ("modified", MASKED)


async def test_custom_rulebook(tmp_path):
    rulebook = (
        "[RULES]\nG1 Extract every piece of personal data of the supplied types. Return exact spans from the text.\n\n"
        "[TYPE] PERSON\n[DESCRIPTION] A person's name, without titles such as \"Dr.\" or \"Ms\".\n\n"
        "[TYPE] EMPLOYEE_ID\n[DESCRIPTION] An employee number, such as \"E-48213\".\n\n"
        "[TYPE] SALARY\n[DESCRIPTION] A person's pay: salary, bonus or hourly rate, with its currency.\n\n"
        "[TYPE] NOT_AN_ENTITY\nNE1 Names of teams, departments and products, and the company's own name.\n"
    )
    config = write(tmp_path, {"models": [], "custom_data": {"redefiner": {"rulebook": rulebook}},
                              "rails": {"input": {"flows": ["redefiner local mask pii on input"]}}})
    text = "Dr. Maria Okafor (E-40917) joins the Payments team at Acme on a salary of $96,500."
    result = await LLMRails(config).check_async([{"role": "user", "content": text}], rail_types=[RailType.INPUT])
    assert result.content == "Dr. [PERSON] ([EMPLOYEE_ID]) joins the Payments team at Acme on a salary of [SALARY]."


MAIN_V2 = """import core
import llm
import guardrails

flow input rails $input_text
  {flow}

flow main
  global $user_message
  activate llm continuation
  user said something
  bot say "Received: {{$user_message}}"
"""


REFUSAL = "I'm sorry, I can't respond to that."


@pytest.mark.parametrize("flow, reply", [("redefiner local mask pii on input", f"Received: {MASKED}"),
                                         ("redefiner local detect pii on input", REFUSAL)])
async def test_colang_2(tmp_path, flow, reply):
    config = write(tmp_path, {"colang_version": "2.x", "models": []}, "2.x", MAIN_V2.format(flow=flow))
    response = await LLMRails(config).generate_async(messages=[{"role": "user", "content": TEXT}])
    assert response["content"] == reply
