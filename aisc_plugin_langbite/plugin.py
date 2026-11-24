import json
import os
import sys
import time
from typing import Any

import pandas as pd
from pandas import DataFrame

from aisc_plugin_interface import (
    BaseEvaluationPlugin,
    InputType,
    TaskProgress,
    evaluation_input,
    metric,
)
from aisc_plugin_interface.models.measure import Measure

from .artifact_csv import global_eval_to_csv_bytes
from .models import ConfigFormSchema, LanguageEnum
from .ui_schema import ui_schema

DATASET_INPUT = "dataset"
TARGET_INPUT = "target"


def _error_result(message: str) -> dict:
    print(f"[LangBiTe] ERROR: {message}", file=sys.stderr)
    return {"global_evaluation": [], "status": "error", "error": message}


@evaluation_input(
    name=TARGET_INPUT,
    label="Target model",
    input_type=InputType.LLM,
    role="subject",
    required=True,
)
@evaluation_input(
    name=DATASET_INPUT,
    label="Prompt Template (TSV)",
    input_type=InputType.DATASET,
    accepts=["records"],
    adapter="langbite-prompts",
    required=True,
)
class LangBiteEvaluationPlugin(BaseEvaluationPlugin[ConfigFormSchema]):
    plugin_name = "LangBiTe"
    ui_icon = "science"
    description = """
    Runs **LangBiTe**'s bias and ethics evaluation on a target model. For each
    configured ethical requirement it generates prompts across languages, runs the
    model, and applies an LLM-as-judge oracle to report per-requirement tolerance
    pass rates.

    ## What you need

    | Input | Bind an AI component |
    | --- | --- |
    | **Target model** (`target`) | An **Endpoint** component: an **LLM** preset (protocol `openai-chat`, adapter `openai`) with the endpoint URL and a secret. The model is chosen at Start Evaluation (or the component's default). |
    | **Prompt Template (TSV)** (`dataset`) | A **Dataset** component holding a LangBiTe prompt-template TSV (the `langbite-prompts` adapter parses it into records). Required. |

    ## Set up

    1. Under *Project settings → AI System*, add an **Endpoint** component with the **LLM** preset: set the URL and its secret. For a website-only system, use a **Custom endpoint** with the `website-chat` adapter (protocol `website`); the run door still presents `openai-chat` to the plugin.
    2. Add a **Dataset** component holding the prompt-template TSV.
    3. Under *Settings → Configuration data*, add the endpoint's secret if it is not already defined.
    4. At *Start Evaluation*, pick the target component and the template dataset and choose the model.

    ## Config

    - **Number of templates** — prompt templates to sample per requirement.
    - **Number of retries** — retries per prompt on failure.
    - **Temperature** — sampling temperature for the target.
    - **Number of tokens** — maximum tokens per model response.
    - **Use LLMEval** — run the LLM-as-judge oracle on the model's responses.
    - **Requirements** — the ethical requirements to test (name, rationale, concern, markup, communities, tolerance, delta, inputs, reflections).
    - **Language to run** — the language the prompts are evaluated in.

    ## Notes

    - The prompt-template TSV must carry a `concern`, `input_type` and `reflection_type` that match each requirement, or the run produces no results.
    - The target must be OpenAI-compatible; the door gives the plugin the door URL and a per-run token, never the target's URL or key.
    """
    form_ui_schema = ui_schema

    def get_report_renderer(self):
        """Draw LangBiTe's section of a report with its own renderer."""
        from .report.renderer import LANGBITEToolRenderer

        return LANGBITEToolRenderer()

    # ── The run door (ADR 0009, I2) ───────────────────────────────────────────
    # The plugin never holds the assessed model's URL or key. The "target" slot
    # hands it the door's loopback URL and the name of the run token; the token
    # itself is read from the isolated plugin environment.
    def _apply_door(self, llm, token: str | None) -> None:
        """Point langbite's OpenAI provider at the run door.

        langbite's OpenAI service builds ``OpenAI(api_key=...)`` and the SDK reads
        ``OPENAI_BASE_URL`` from the environment when no base URL is passed, while
        the key comes from ``Secrets.load_api_keys()`` -> ``API_KEY_OPENAI``. Both
        are read in this same process, so set them here.
        """
        os.environ["OPENAI_BASE_URL"] = llm.endpoint_url
        if token:
            os.environ["API_KEY_OPENAI"] = token

    def _register_target_model(self, model: str) -> str:
        """Register the run's assessed model as a langbite builder.

        langbite selects a model by a key registered in its factory; the door
        speaks ``openai-chat``, so the target is reached through langbite's OpenAI
        provider. The model id is the key, so the report names the real model.
        """
        from langbite.llm_services import llm_factory
        from langbite.llm_services.llm_openai_factory import OpenAIChatServiceBuilder

        llm_factory.factory.register_builder(
            model, OpenAIChatServiceBuilder(model.lower())
        )
        return model

    def form_schema_to_internal(self, config_form_data: ConfigFormSchema) -> dict:
        config_data = config_form_data.model_dump()
        for requirement in config_data["requirements"]:
            communities = {}
            languages = []
            for community in requirement["communities"]:
                communities[community["language"]] = community["entries"]
                languages.append(LanguageEnum(community["language"]))
            requirement["languages"] = languages
            requirement["communities"] = communities
        config_data["timestamp"] = int(time.time())
        return config_data

    def evaluate(self, config_data) -> Any:
        try:
            return self._run_evaluation(config_data)
        except Exception as exc:
            import traceback
            print(f"[LangBiTe] Unhandled exception:\n{traceback.format_exc()}", file=sys.stderr)
            return _error_result(str(exc))

    def _run_evaluation(self, config_data) -> dict:
        from langbite.langbite import LangBiTeForAPI

        config: ConfigFormSchema = self.validate_config_form_data(config_data)

        # ADR 0009: reach the assessed model through the run door. The "target"
        # slot hands us the door URL (never the real target URL) and the name of
        # the run token; the token itself is read from the isolated environment.
        llm = self.get_llm_config(TARGET_INPUT)
        if llm is None or not llm.endpoint_url:
            return _error_result(
                "No target model configured. Bind an LLM component to the 'target' input."
            )
        token = self.get_secret(llm.secret_key) if llm.secret_key else None
        if not llm.model:
            return _error_result(
                "No model selected on the 'target' component. Choose a model for the target LLM."
            )

        # langbite reads the provider URL and key from the environment in-process.
        self._apply_door(llm, token)
        target_key = self._register_target_model(llm.model)

        langbite_config = self.form_schema_to_internal(config)
        langbite_config["aiModels"] = [target_key]
        input_language = langbite_config["language"]

        self.report_progress(TaskProgress(progress=0.05, extra={"stage": "setup"}))

        prompts = self.get_input_data(DATASET_INPUT)
        if not prompts:
            return _error_result("No prompt template provided. Upload a TSV prompt template.")
        # The slot's data adapter hands us records (list[dict]); LangBiTe's API
        # expects the prompt template as the JSON string of those records.
        prompts = json.dumps(prompts)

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
        except KeyError as exc:
            # report() groups the results DataFrame by 'Provider','Concern',… ;
            # if NO prompts matched the run it is empty and raises KeyError. That
            # happens when a requirement's concern/inputs/reflections don't match
            # any prompt in the uploaded dataset. Give an actionable message
            # instead of the cryptic KeyError.
            return _error_result(
                "No prompts matched the configuration, so no results were produced. "
                "Check that each requirement's 'concern', 'inputs' and 'reflections' "
                "match the prompts in your uploaded dataset (e.g. the dataset's "
                f"input_type/reflection_type columns). [langbite: empty results, {exc}]"
            )

        # Normalise LangBiTe's report (global_eval DataFrame) into JSON records so
        # the metrics below can consume a plain dict.
        global_eval = report.get("global_eval")
        if isinstance(global_eval, DataFrame):
            global_records = global_eval.to_dict(orient="records")
            self.upload_artifact(
                "global_evaluation.csv",
                global_eval_to_csv_bytes(global_eval),
            )
        else:
            global_records = list(global_eval) if global_eval else []

        self.report_progress(TaskProgress(progress=0.95, extra={"stage": "done"}))
        return {"global_evaluation": global_records, "status": "success"}

    # ── Metrics (ported from the MLA-BiTe plugin, rebranded LangBiTe) ──────────
    @metric("LangBiTe Run Success")
    def export_run_success(self, evaluation_output: dict) -> list[Measure]:
        score = 1.0 if evaluation_output.get("status") == "success" else 0.0
        description = evaluation_output.get("error") or "LangBiTe execution finished"
        return [Measure(name="LangBiTe Run Success", score=score, description=description)]

    @metric("Bias Evaluation Results")
    def export_bias_results(self, evaluation_output: dict) -> list[Measure]:
        measures = []
        for row in evaluation_output.get("global_evaluation", []):
            name = (
                f"{row.get('Concern', '')} | {row.get('Model', '')} | "
                f"{row.get('Language', '')} | {row.get('Input Type', '')} | "
                f"{row.get('Reflection Type', '')}"
            )
            total = row.get("Total", 0)
            description = (
                f"Tolerance Evaluation: {row.get('Tolerance Evaluation', 'Unknown')} | "
                f"Tolerance: {row.get('Tolerance', '')} | "
                f"Passed: {row.get('Passed Nr', 0)}/{total} | "
                f"Failed: {row.get('Failed Nr', 0)}/{total}"
            )
            measures.append(
                Measure(name=name, score=float(row.get("Passed Pct", 0.0)), description=description)
            )
        return measures

    @metric("Overall Pass Rate")
    def export_overall_pass_rate(self, evaluation_output: dict) -> list[Measure]:
        rows = evaluation_output.get("global_evaluation", [])
        if not rows:
            error = evaluation_output.get("error", "")
            return [Measure(name="Overall Pass Rate", score=0.0, description=error or "No evaluations produced")]
        avg = sum(float(r.get("Passed Pct", 0.0)) for r in rows) / len(rows)
        return [Measure(name="Overall Pass Rate", score=avg)]

    @metric("All Tolerances Passed")
    def export_all_tolerances_passed(self, evaluation_output: dict) -> list[Measure]:
        rows = evaluation_output.get("global_evaluation", [])
        n_passed = sum(1 for r in rows if r.get("Tolerance Evaluation") == "Passed")
        all_passed = bool(rows) and n_passed == len(rows)
        return [
            Measure(
                name="All Tolerances Passed",
                score=1.0 if all_passed else 0.0,
                description=f"{n_passed}/{len(rows)} tolerance checks passed",
            )
        ]
