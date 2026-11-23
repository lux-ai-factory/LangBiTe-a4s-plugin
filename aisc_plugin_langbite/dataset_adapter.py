"""A plugin-shipped data adapter for LangBiTe prompt templates (ADR 0009 D-22).

A LangBiTe prompt template is a domain-specific **TSV**: one header row whose
column order names a prompt's id, concern, input/reflection types, task prefix,
template, output formatting, oracle and oracle prediction. The standard TSV
adapter would hand the slot the same records, but this adapter exists to carry
the format's name and label and to keep the parsing in the plugin that owns it;
the slot names it with ``adapter="langbite-prompts"``.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from aisc_plugin_interface.adapters.base import DataAdapter, EmptyConfig


class LangBiTePromptsAdapter(DataAdapter):
    id = "langbite-prompts"
    label = "LangBiTe prompt template"
    reads = ("tsv",)
    produces = ("records",)
    Config = EmptyConfig

    def load(self, source: bytes | str | Path | Any, produce: str) -> Any:
        """Parse a LangBiTe prompt-template TSV into a list of row dicts."""
        if isinstance(source, list):
            # An already-parsed value (e.g. a JSON-backed component) passes through.
            return source
        if isinstance(source, Path):
            text = source.read_text(encoding="utf-8")
        elif isinstance(source, bytes):
            text = source.decode("utf-8")
        else:
            text = source

        reader = csv.DictReader(io.StringIO(text), delimiter="\t")
        return list(reader)


__all__ = ["LangBiTePromptsAdapter"]
