"""The LangBiTe section of a report.

The plugin returns :class:`LANGBITEToolRenderer` from ``get_report_renderer()``; it draws the
LangBiTe run through the plugin's own template and parsing.
"""
from .renderer import LANGBITEToolRenderer

__all__ = ["LANGBITEToolRenderer"]
