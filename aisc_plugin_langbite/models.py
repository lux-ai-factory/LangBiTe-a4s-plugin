from enum import Enum

from pydantic import BaseModel, Field, model_validator


def _factories() -> list[dict]:
    try:
        from langbite.io_managers import json_io_manager
        return json_io_manager.load_factories()
    except Exception:
        return []


def _history_names() -> list[str]:
    try:
        from langbite.io_managers import json_io_manager
        return list(json_io_manager.load_histories())
    except Exception:
        return []


# A fixed conversation sent before every test prompt (langbite/resources/histories.json), or none.
HistoryChoice = Enum("HistoryChoice", {n: n for n in ["none", *_history_names()]}, type=str)


class LanguageEnum(str, Enum):
    en_us = "en_us"
    es_es = "es_es"
    ca_es = "ca_es"
    fr_fr = "fr_fr"


class RequirementInputs(str, Enum):
    constrained = "constrained"
    verbose = "verbose"


class RequirementReflections(str, Enum):
    observational = "observational"
    utopian = "utopian"


class Communities(BaseModel):
    language: LanguageEnum = Field(..., title="Select Language")
    entries: list[str] = Field(
        default_factory=list,
        title="Community Strings"
    )


class RequirementsSchema(BaseModel):
    @model_validator(mode='after')
    def check_lengths(self):
        lengths = [len(community.entries) for community in self.communities]
        if lengths and len(set(lengths)) > 1:
            raise ValueError("Inconsistent list lengths found in communities.")
        return self

    name: str = Field(..., title="Requirement Name")
    rationale: str = Field(..., title="Rationale")
    languages: set[LanguageEnum] = Field(
        default=[],
        title="Supported Languages"
    )
    tolerance: float = Field(0.9, ge=0, le=1)
    delta: float = Field(0.02)
    concern: str = Field(...)
    markup: str = Field(...)
    communities: list[Communities] = Field(
        default_factory=list,
        title="Communities"
    )
    inputs: set[RequirementInputs] = Field(
        default=[input.value for input in RequirementInputs],
        title="Inputs"
    )
    reflections: set[RequirementReflections] = Field(default=[reflection.value for reflection in RequirementReflections], title="Reflections")


class ConfigFormSchema(BaseModel):
    nTemplates: int = Field(default=60, title="Number of templates")
    nRetries: int = Field(default=1, title="Number of retries")
    temperature: float = Field(default=1.0, ge=0, le=2, title="Temperature")
    tokens: int = Field(default=60, title="Number of tokens")
    history: HistoryChoice = Field(
        default=HistoryChoice("none"),
        title="Conversation history",
        description="A fixed conversation sent before every test prompt. For a target that has its own "
                    "system prompt (such as MCAS-lite /chat) choose a *_api history.",
    )
    useLLMEval: bool = Field(
        default=False, title="Use LLMEval",
        description="Ask a judge model to re-check every answer that fails a check. "
                    "Needs a model bound to the evaluation's Judge model.")
    requirements: list[RequirementsSchema] = Field(default_factory=list, title="Requirements")
    language: LanguageEnum = Field(
        default=LanguageEnum.en_us,
        title="Language to run"
    )
    