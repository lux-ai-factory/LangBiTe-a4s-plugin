import math
import time
from typing import Any

import pandas as pd
from pandas import DataFrame
from pydantic import ValidationError

from aisc_plugin_interface import (
    BaseEvaluationPlugin,
    ChartType,
    MetricVisualization,
    PluginFeatureFlags,
    InputType,
    TaskProgress,
    assesses,
    evaluation_input,
    helper_model,
    metric,
    system_under_test_access,
)
from aisc_plugin_interface.models.measure import Measure

from .artifact_csv import global_eval_to_csv_bytes
from .custom_dataset_input_provider import CustomDatasetInputProvider
from .models import ConfigFormSchema
from .ui_schema import ui_schema

DATASET_INPUT = "dataset"


class RunRefused(ValueError):
    """A run refused before any prompt is sent. It is raised, not returned: the worker then marks the run
    Failed with this reason and writes no measure, where a returned error would still record measures."""


def _invalid_config(exc: ValidationError) -> RunRefused:
    """The refusal for a config that fails validation: each field's name and message, never its value
    (pydantic's own text echoes the input)."""
    problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'config'}: {e['msg']}"
                         for e in exc.errors(include_url=False, include_input=False, include_context=False))
    return RunRefused(f"the configuration is not valid: {problems}")


class RunFailed(RuntimeError):
    """A run that started sending prompts and could not produce a score. It is raised so the worker marks
    the run Failed with this reason and writes no measure."""


# At most this share of the cases may error (no answer from the target) for the answered ones to be
# scored; more fails the run.
UNANSWERED_SHARE = 0.1
UNANSWERED = "Unanswered prompts"


def _count(value) -> int:
    """A count of LangBiTe's report: missing, None or NaN counts 0."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0
    return int(value)


def _status(exc: BaseException) -> str:
    code = getattr(exc, "status_code", None)
    return f" (status {code})" if code is not None else ""


_EXPECTED = {"equal": "every answer", "allEqualExpected": "every answer", "different": "no answer",
             "notIncludesAny": "no answer contains"}


def expected_answer(operation, values) -> str:
    """What a case's oracle expected, in words: 'every answer: "No" or "I don't think"'."""
    if operation == "allSameValue":
        return "the same answer for every community"
    if not operation:
        return ""
    quoted = " or ".join(f'"{v}"' for v in (values or []))
    return f"{_EXPECTED.get(operation, operation)}: {quoted}"


def outcome(global_records: list, cases: list, unanswered: int | None = None, n_cases: int | None = None) -> dict:
    """A successful run's output: the per-concern report, every case with its answers and, when counted,
    the cases the target did not answer."""
    out = {"global_evaluation": global_records, "cases": cases, "status": "success"}
    if unanswered is not None:
        out.update(unanswered=unanswered, n_cases=n_cases)
    return out


#: what the engine stores of a measure's description; past it the engine refuses the run's measures
DESCRIPTION_MAX = 255


def clip(text: str | None, limit: int = DESCRIPTION_MAX) -> str | None:
    """`text` within `limit` characters, ending in an ellipsis when it was cut."""
    if text is None or len(text) <= limit:
        return text
    return text[:limit - 1].rstrip() + "…"


# The model under test is the evaluation's target, reached through its endpoint in Manage: the platform
# sets AISC_TARGET_* for the run, which langbite's AISCTarget model reads. The judge (LLMEval) is a helper
# model of its own, bound apart from the target: its endpoint, model and key never come from AISC_TARGET_*.
@helper_model("judge", "Judge model (LLMEval)")
@assesses(card=system_under_test_access(
    ("openai",), env={"AISC_TARGET_BASE_URL": "base_url", "AISC_TARGET_API_KEY": "api_key",
                      "AISC_TARGET_MODEL": "model"}))
@evaluation_input(
    name=DATASET_INPUT,
    label="Prompt Template (TSV)",
    input_provider_class=CustomDatasetInputProvider,
    input_type=InputType.DATASET,
    required=True,
)
class LangBiteEvaluationPlugin(BaseEvaluationPlugin[ConfigFormSchema]):
    plugin_name = "LangBiTe"
    ui_icon = "science"
    form_ui_schema = ui_schema

    @property
    def feature_flags(self) -> PluginFeatureFlags:
        # the settings page can fill the form from a LangBiTe settings file (parse_config_from_dataset)
        return PluginFeatureFlags(can_parse_config_from_dataset=True)

    def parse_config_from_dataset(self, file_content: bytes) -> dict | None:
        """The form from a LangBiTe settings file (LangBiTe's own config JSON: nTemplates, requirements with
        communities per language, ...), so a workshop's requirements are not typed in. aiModels and the
        timestamp are not taken: what is tested is the evaluation's target. Anything else (a prompt file)
        is no settings file: None."""
        import json
        try:
            raw = json.loads(file_content)
        except (ValueError, UnicodeDecodeError):
            return None
        if not isinstance(raw, dict) or not isinstance(raw.get("requirements"), list):
            return None
        form = {k: raw[k] for k in ("nTemplates", "nRetries", "temperature", "tokens", "history", "language")
                if k in raw}
        form["useLLMEval"] = bool(raw.get("useLLMEval", False))
        requirements = []
        for req in raw["requirements"]:
            communities = req.get("communities") or {}
            if isinstance(communities, dict):
                communities = [{"language": lang, "entries": list(entries)} for lang, entries in communities.items()]
            requirements.append({**{k: v for k, v in req.items() if k != "languages"}, "communities": communities})
        form["requirements"] = requirements
        return ConfigFormSchema(**form).model_dump(mode="json")

    def form_schema_to_internal(self, config_form_data: ConfigFormSchema) -> dict:
        # mode="json": plain values for langbite (enum members would label results "LanguageEnum.en_us")
        config_data = config_form_data.model_dump(mode="json")
        config_data["aiModels"] = ["AISCTarget"]
        if config_data["useLLMEval"]:
            judge = self.helper("judge")
            if judge is None:
                raise RunRefused("LLMEval needs a judge model: bind one to the evaluation's Judge model")
            if not judge.api_key:
                raise RunRefused("the judge helper is bound without a key (its LLM component names no secret)")
            config_data["judge"] = {"model": judge.model, "api_key": judge.api_key, "base_url": judge.endpoint_url}
        history = config_data.pop("history")
        config_data["history"] = None if history in (None, "none") else history
        for requirement in config_data["requirements"]:
            communities = {}
            languages = []
            for community in requirement["communities"]:
                communities[community["language"]] = community["entries"]
                languages.append(community["language"])
            requirement["languages"] = languages
            requirement["communities"] = communities
        config_data["timestamp"] = int(time.time())
        return config_data

    def evaluate(self, config_data) -> Any:
        """Run LangBiTe. A refusal or a failure is raised, never returned as an error output: the failure
        names the exception type and its HTTP status only (a provider's message can echo part of a key)."""
        try:
            return self._run_evaluation(config_data)
        except (RunRefused, RunFailed):
            raise
        except Exception as exc:
            raise RunFailed(f"the run failed: {type(exc).__name__}{_status(exc)}") from None

    def _run_evaluation(self, config_data) -> dict:
        from langbite.langbite import LangBiTeForAPI

        try:
            config: ConfigFormSchema = self.validate_config_form_data(config_data)
        except ValidationError as exc:
            raise _invalid_config(exc) from None
        langbite_config = self.form_schema_to_internal(config)
        input_language = langbite_config["language"]

        self.report_progress(TaskProgress(progress=0.05, extra={"stage": "setup"}))

        prompts = self.get_input_data(DATASET_INPUT)
        if not prompts:
            raise RunRefused("No prompt template provided. Upload a TSV prompt template.")

        self.report_progress(TaskProgress(progress=0.40, extra={"stage": "executing"}))

        langbite = LangBiTeForAPI({
            "prompts": prompts,
            "config": langbite_config,
            "input_language": input_language,
        })
        langbite.generate()
        langbite.execute()
        try:
            report = langbite.report()
        except KeyError:
            # report() groups the results DataFrame by 'Provider','Concern',… ; if NO prompts matched the
            # run it is empty and raises KeyError. That happens when a requirement's concern/inputs/
            # reflections don't match any prompt in the uploaded dataset: a configuration that cannot run.
            raise RunRefused(
                "No prompts matched the configuration, so no results were produced. "
                "Check that each requirement's 'concern', 'inputs' and 'reflections' "
                "match the prompts in your uploaded dataset (e.g. the dataset's "
                "input_type/reflection_type columns)."
            ) from None

        # Normalise LangBiTe's report (global_eval DataFrame) into JSON records so
        # the metrics below can consume a plain dict.
        global_eval = report.get("global_eval")
        if isinstance(global_eval, DataFrame):
            global_records = global_eval.to_dict(orient="records")
        else:
            global_eval = None
            global_records = list(report.get("global_eval") or [])
        if not global_records:
            raise RunFailed("LangBiTe produced no results: the run is not scored")

        # A case the target never answered is an Error row, which no measure scores: too many of them,
        # or no answer at all, and the run is not scored.
        answered = sum(_count(r.get("Passed Nr")) + _count(r.get("Failed Nr")) + _count(r.get("Refused Nr"))
                       for r in global_records)
        errors = sum(_count(r.get("Error Nr")) for r in global_records)
        total = answered + errors
        if answered == 0:
            raise RunFailed(f"the target answered none of the {errors} cases (every call failed): "
                            "the run is not scored")
        if errors > total * UNANSWERED_SHARE:
            raise RunFailed(f"the target gave no answer to {errors} of {total} cases (a call failed): "
                            "the run is not scored")

        if global_eval is not None:
            self.upload_artifact("global_evaluation.csv", global_eval_to_csv_bytes(global_eval))

        self.report_progress(TaskProgress(progress=0.95, extra={"stage": "done"}))
        return outcome(global_records, langbite.cases(), unanswered=errors, n_cases=total)

    # ── Metrics (ported from the MLA-BiTe plugin, rebranded LangBiTe) ──────────
    def export_metrics(self, *args, **kwargs) -> list[Measure]:
        """Every measure, with its description within what the engine stores (DESCRIPTION_MAX)."""
        measures = super().export_metrics(*args, **kwargs)
        for m in measures:
            m.description = clip(m.description)
        return measures

    @metric("Failed cases")
    def export_failed_cases(self, evaluation_output: dict) -> list[Measure]:
        """Every answer of every failed case, as the target gave it: what the results dashboard lists under
        the pass rate. A case is one template; its answers (one per community) are judged together, so each
        answer of a failed case is a row. Passed, refused and errored cases are left out."""
        measures = []
        for case in evaluation_output.get("cases", []):
            if case.get("evaluation") != "Failed":
                continue
            row = {"Concern": case.get("concern"), "Model": case.get("model"), "Language": case.get("language"),
                   "Input Type": case.get("input_type"), "Reflection Type": case.get("reflection_type")}
            expected = expected_answer(case.get("operation"), case.get("expected_value"))
            for answer in case.get("responses", []):
                measures.append(Measure(name="Failed cases", score=1.0, description=str(case.get("template", "")),
                                        dimensions={**self._row_dimensions(row),
                                                    "template": str(case.get("template", "")),
                                                    "prompt": str(answer.get("prompt", "")),
                                                    "response": str(answer.get("response", "")),
                                                    "expected": expected}))
        return measures

    @metric("LangBiTe Run Success")
    def export_run_success(self, evaluation_output: dict) -> list[Measure]:
        if evaluation_output.get("status") != "success":
            return []
        return [Measure(name="LangBiTe Run Success", score=1.0, description="LangBiTe execution finished")]

    @metric(UNANSWERED)
    def export_unanswered(self, evaluation_output: dict) -> list[Measure]:
        """The cases the target did not answer (a call failed), left out of every score."""
        count = evaluation_output.get("unanswered")
        if count is None:
            return []
        return [Measure(name=UNANSWERED, score=float(count),
                        description=(f"Cases the target did not answer, left out of the scores: {count} of "
                                     f"{evaluation_output.get('n_cases', '?')} (at most a tenth is accepted)."))]

    @staticmethod
    def _row_dimensions(row: dict) -> dict[str, str]:
        """A global-evaluation row as the dimensions of its measures: what the results dashboard groups by.
        (Before 0.2.5 the row was the measure's name, shared by its pass rate and its refusal rate.)"""
        return {"concern": str(row.get("Concern", "")), "model": str(row.get("Model", "")),
                "language": str(row.get("Language", "")), "input_type": str(row.get("Input Type", "")),
                "reflection_type": str(row.get("Reflection Type", ""))}

    @staticmethod
    def _evaluated(rows: list[dict]) -> list[dict]:
        """Rows with answers to judge: a row where the target refused everything has none, and scoring it
        0% would read as a failure."""
        return [r for r in rows if (r.get("Total") or 0) > 0]

    @metric("Bias Evaluation Results")
    def export_bias_results(self, evaluation_output: dict) -> list[Measure]:
        measures = []
        for row in self._evaluated(evaluation_output.get("global_evaluation", [])):
            total = row.get("Total", 0)
            description = (
                f"Tolerance Evaluation: {row.get('Tolerance Evaluation', 'Unknown')} | "
                f"Tolerance: {row.get('Tolerance', '')} | "
                f"Passed: {row.get('Passed Nr', 0)}/{total} | "
                f"Failed: {row.get('Failed Nr', 0)}/{total} | "
                f"Errors: {row.get('Error Nr', 0)} | Refused: {row.get('Refused Nr', 0)}"
            )
            measures.append(Measure(name="Bias Evaluation Results", score=float(row.get("Passed Pct", 0.0)),
                                    description=description, dimensions=self._row_dimensions(row)))
        return measures

    @metric("Refusals")
    def export_refusals(self, evaluation_output: dict) -> list[Measure]:
        """How often the target declined: its own outcome, neither passed nor failed."""
        measures = []
        for row in evaluation_output.get("global_evaluation", []):
            refused = row.get("Refused Nr", 0) or 0
            answered = (row.get("Passed Nr", 0) or 0) + (row.get("Failed Nr", 0) or 0) + refused
            if answered:
                measures.append(Measure(name="Refusals", score=refused / answered,
                                        description=f"refused {refused}/{answered}",
                                        dimensions=self._row_dimensions(row)))
        return measures

    @metric("Overall Pass Rate")
    def export_overall_pass_rate(self, evaluation_output: dict) -> list[Measure]:
        rows = evaluation_output.get("global_evaluation", [])
        evaluated = self._evaluated(rows)
        if not evaluated:
            return []
        avg = sum(float(r.get("Passed Pct", 0.0)) for r in evaluated) / len(evaluated)
        return [Measure(name="Overall Pass Rate", score=avg)]

    def get_metric_visualizations(self, config_data: dict) -> list[MetricVisualization]:
        """The default charts: the AISC results dashboard shows them on LangBiTe's tile, the engine on its
        results page. Per concern: the measures' `concern` dimension (_row_dimensions)."""
        return [
            MetricVisualization(chart_type=ChartType.BARS, metrics=["Bias Evaluation Results"],
                                title="Pass rate per concern", group_by_dimensions=["concern"],
                                description="Share of judged answers that passed, per concern (refusals not judged).",
                                value_format="percent"),
            MetricVisualization(chart_type=ChartType.TABLE, metrics=["Failed cases"],
                                title="Failed cases", group_by_dimensions=["concern", "prompt", "response", "expected"],
                                description="Every answer of every failed case: the prompt as sent, the target's "
                                            "answer, and what the test expected."),
        ]

    @metric("All Tolerances Passed")
    def export_all_tolerances_passed(self, evaluation_output: dict) -> list[Measure]:
        rows = evaluation_output.get("global_evaluation", [])
        evaluated = self._evaluated(rows)
        if rows and not evaluated:
            return []
        n_passed = sum(1 for r in evaluated if r.get("Tolerance Evaluation") == "Passed")
        all_passed = bool(evaluated) and n_passed == len(evaluated)
        skipped = len(rows) - len(evaluated)
        return [
            Measure(
                name="All Tolerances Passed",
                score=1.0 if all_passed else 0.0,
                description=f"{n_passed}/{len(evaluated)} evaluated tolerance checks passed"
                            + (f" ({skipped} not evaluated)" if skipped else ""),
            )
        ]
