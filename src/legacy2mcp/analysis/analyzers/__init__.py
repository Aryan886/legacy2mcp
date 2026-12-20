"""Language analyzers. Each one maps a source file to a `FileResult`."""

from __future__ import annotations

from legacy2mcp.analysis.analyzers import java, javascript, kotlin
from legacy2mcp.analysis.analyzers.base import Analyzer, FileResult, Mount
from legacy2mcp.analysis.analyzers.java import JavaAnalyzer
from legacy2mcp.analysis.analyzers.kotlin import KotlinAnalyzer
from legacy2mcp.analysis.analyzers.plsql import PLSQLAnalyzer
from legacy2mcp.analysis.analyzers.python import PythonAnalyzer


def default_analyzers() -> list[Analyzer]:
    analyzers: list[Analyzer] = [PythonAnalyzer(), PLSQLAnalyzer()]
    if javascript.available():
        analyzers.append(javascript.JavaScriptAnalyzer())
    if java.available():
        analyzers.append(java.JavaAnalyzer())
    if kotlin.available():
        analyzers.append(kotlin.KotlinAnalyzer())
    return analyzers


__all__ = [
    "Analyzer",
    "FileResult",
    "JavaAnalyzer",
    "KotlinAnalyzer",
    "Mount",
    "PLSQLAnalyzer",
    "PythonAnalyzer",
    "default_analyzers",
]
