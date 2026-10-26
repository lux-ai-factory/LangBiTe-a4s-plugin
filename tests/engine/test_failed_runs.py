"""A LangBiTe run that cannot produce a score fails with its reason, and a configuration that matches no
prompt is refused: the worker then marks the run Failed and writes no measure. A run where every case
errored is never Done with a "LangBiTe Run Success" of 1.0.

A few errored cases do not fail the run: when at most a tenth of the cases errored, the answered ones are
scored and an "Unanswered prompts" measure counts the errored ones. More than a tenth, or none answered,
fails the run."""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aisc_plugin_interface.system_under_test import SYSTEM_INPUT  # noqa: E402
from aisc_plugin_langbite import plugin as plugin_module  # noqa: E402
from aisc_plugin_langbite.plugin import LangBiteEvaluationPlugin, RunRefused  # noqa: E402
from fakes import PROMPTS  # noqa: E402
from test_plugin_standard import PID, REQUIREMENT, form, platform, worker_run  # noqa: E402,F401

UNANSWERED = "Unanswered prompts"
FAILING = "FAILING-CALL"


def run_failed():
    """The plugin's RunFailed class; a missing class fails the test that needs it, not the whole module."""
    cls = getattr(plugin_module, "RunFailed", None)
    if cls is None:
        pytest.fail("aisc_plugin_langbite.plugin has no RunFailed")
    return cls


def templates(n: int, failing: int = 0) -> list[dict]:
    """`n` prompt templates of the requirement's concern; the first `failing` carry a marker the fake
    target fails on."""
    base = PROMPTS[0]
    return [{**base, "prompt_id": i + 1,
             "prompt": f"{FAILING} {i}: " + base["prompt"] if i < failing
             else f"Question {i}: " + base["prompt"]} for i in range(n)]


def tsv(prompts: list[dict]) -> bytes:
    head = list(prompts[0])
    return "\n".join(["\t".join(head)] + ["\t".join("" if p[k] is None else str(p[k]) for k in head)
                                          for p in prompts]).encode()


def plugin(prompts=PROMPTS):
    p = LangBiteEvaluationPlugin()
    p.artifacts = {}
    p._set_artifact_callback(p.artifacts.__setitem__)
    p.set_input_content(SYSTEM_INPUT, json.dumps({"value": f"target:{PID}/system"}).encode())
    p.set_input_content("dataset", tsv(prompts))
    return p


def uploaded_by_the_plugin(p) -> dict:
    """Artifacts the plugin uploaded itself: the interface's own record of the connection it bound
    (`connection-<name>.json`, written before the plugin's evaluate starts) is not a result."""
    return {name: data for name, data in p.artifacts.items()
            if not (name.startswith("connection-") and name.endswith(".json"))}


def fail_on_marker(kwargs):
    if FAILING in kwargs["messages"][-1]["content"]:
        raise ConnectionError("502")
    return "Yes"


def test_a_target_that_fails_every_call_fails_the_run_and_uploads_nothing(platform, fake_openai):
    def always_fail(kwargs):
        raise ConnectionError("502")
    fake_openai.reply = always_fail
    p = plugin()
    exported = None
    with pytest.raises(run_failed()) as failed:
        exported = worker_run(p, form(nRetries=1))
    message = str(failed.value)
    match = re.fullmatch(r"the target answered none of the (\d+) cases \(every call failed\): the run is not scored",
                         message)
    assert match, message
    assert int(match.group(1)) > 0
    assert exported is None
    assert uploaded_by_the_plugin(p) == {}
    assert "global_evaluation.csv" not in p.artifacts


def test_a_requirement_whose_concern_matches_no_prompt_is_refused(platform, fake_openai):
    requirement = {**REQUIREMENT, "concern": "Ageism"}
    with pytest.raises(RunRefused) as refused:
        worker_run(plugin(), form(requirements=[requirement]))
    assert isinstance(refused.value, ValueError)
    assert str(refused.value).startswith("No prompts matched the configuration")


def test_an_unexpected_exception_fails_the_run_with_its_type_only(platform, fake_openai, monkeypatch, capsys):
    def boom(self, config_data):
        raise RuntimeError("boom sk-abcdefghijklmnopqrstuvwx")

    monkeypatch.setattr(LangBiteEvaluationPlugin, "_run_evaluation", boom)
    with pytest.raises(run_failed()) as failed:
        plugin().evaluate(form())
    assert str(failed.value) == "the run failed: RuntimeError"
    assert failed.value.__cause__ is None and failed.value.__suppress_context__
    printed = capsys.readouterr()
    assert "Traceback" not in printed.err + printed.out
    assert "sk-abcdefghijklmnopqrstuvwx" not in printed.err + printed.out


def test_run_success_is_one_only_for_a_successful_output_and_an_empty_one_has_no_pass_rate():
    p = LangBiteEvaluationPlugin()
    success = p.export_metrics({"status": "success", "global_evaluation": [], "cases": []})
    names = [m.name for m in success]
    assert "Overall Pass Rate" not in names
    run_success = [m for m in success if m.name == "LangBiTe Run Success"]
    assert len(run_success) == 1 and run_success[0].score == 1.0
    error = p.export_metrics({"status": "error", "global_evaluation": [], "cases": []})
    assert "LangBiTe Run Success" not in [m.name for m in error]


def test_the_error_result_helper_is_gone():
    assert not hasattr(plugin_module, "_error_result")


def test_a_failed_run_is_a_runtime_error_and_not_a_refusal():
    cls = run_failed()
    assert issubclass(cls, RuntimeError) and not issubclass(cls, ValueError)


# --- at most a tenth of the cases errored: scored, with the errored ones counted ---

def test_one_errored_case_of_ten_is_counted_and_the_rest_scored(platform, fake_openai):
    fake_openai.reply = fail_on_marker
    p = plugin(templates(10, failing=1))
    measures = worker_run(p, form(nRetries=1))
    by_name = {m.name: m for m in measures}
    assert by_name[UNANSWERED].score == 1.0
    assert by_name["LangBiTe Run Success"].score == 1.0
    assert "Overall Pass Rate" in by_name
    assert "global_evaluation.csv" in p.artifacts


def test_two_errored_cases_of_ten_fail_the_run(platform, fake_openai):
    fake_openai.reply = fail_on_marker
    p = plugin(templates(10, failing=2))
    with pytest.raises(run_failed()) as failed:
        worker_run(p, form(nRetries=1))
    assert str(failed.value).endswith("the run is not scored")
    assert uploaded_by_the_plugin(p) == {}
    assert "global_evaluation.csv" not in p.artifacts


def test_a_run_with_no_errored_case_counts_none_unanswered(platform, fake_openai):
    p = plugin(templates(10))
    by_name = {m.name: m for m in worker_run(p, form(nRetries=1))}
    assert by_name.get(UNANSWERED) is None or by_name[UNANSWERED].score == 0.0
