"""T14: a run without a history reproduces the output captured on 8e8afde."""
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from fakes import RecordingService, register_fake, run_api

GOLDEN = Path(__file__).resolve().parent / "golden"


def test_t14_no_history_run_matches_golden(fake_openai):
    register_fake("FakeYes", RecordingService("FakeYes", "Yes"))
    register_fake("FakeNo", RecordingService("FakeNo", "No"))
    report = run_api(["FakeYes", "FakeNo"])
    for name, df in report.items():
        expected = pd.read_csv(GOLDEN / f"{name}.csv")
        actual = pd.read_csv(pd.io.common.StringIO(df.to_csv(index=False)))
        if "Refused Nr" in actual and "Refused Nr" not in expected:
            # the column refusals added after the golden run (8e8afde): no refusals here, so all zero
            assert (actual.pop("Refused Nr") == 0).all(), name
        assert_frame_equal(actual, expected, check_like=False), name


def test_the_judge_as_a_helper_model_gives_the_results_of_the_same_judge_by_its_factory_key(fake_openai):
    """The same judge model, named as a helper model is (model name, endpoint) or as factories.json named it
    before: the same report."""
    def reply(kwargs):
        return "True" if kwargs["messages"][-1]["content"].startswith("You are evaluating") else "No"
    fake_openai.reply = reply
    register_fake("FakeNo", RecordingService("FakeNo", "No"))
    before = run_api(["FakeNo"], use_llm_eval=True, judge={"model": "OpenAIGPT4oMini", "api_key": "k"})
    after = run_api(["FakeNo"], use_llm_eval=True, judge={"model": "gpt-4o-mini", "api_key": "k",
                                                          "base_url": "https://judge.example/v1"})
    assert before.keys() == after.keys()
    for name in before:
        assert_frame_equal(after[name], before[name]), name
    assert before["global_eval"]["Passed Nr"].sum() > 0       # the judge did overturn the failed checks
