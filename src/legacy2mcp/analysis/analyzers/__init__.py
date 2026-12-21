"""Language analyzers. Each one maps a source file to a `FileResult`."""

from __future__ import annotations

from legacy2mcp.analysis.analyzers import elixir, java, javascript, kotlin, scala


from legacy2mcp.analysis.analyzers import elixir, java, javascript, kotlin, ruby
from legacy2mcp.analysis.analyzers.base import Analyzer, FileResult, Mount
from legacy2mcp.analysis.analyzers.elixir import ElixirAnalyzer
from legacy2mcp.analysis.analyzers.java import JavaAnalyzer
from legacy2mcp.analysis.analyzers.kotlin import KotlinAnalyzer
from legacy2mcp.analysis.analyzers.plsql import PLSQLAnalyzer
from legacy2mcp.analysis.analyzers.python import PythonAnalyzer
from legacy2mcp.analysis.analyzers.scala import ScalaAnalyzer


from legacy2mcp.analysis.analyzers.ruby import RubyAnalyzer


def default_analyzers() -> list[Analyzer]:
    analyzers: list[Analyzer] = [PythonAnalyzer(), PLSQLAnalyzer()]
    if javascript.available():
        analyzers.append(javascript.JavaScriptAnalyzer())
    if java.available():
        analyzers.append(java.JavaAnalyzer())
    if kotlin.available():
        analyzers.append(kotlin.KotlinAnalyzer())
    if elixir.available():
        analyzers.append(elixir.ElixirAnalyzer())
    if scala.available():
        analyzers.append(scala.ScalaAnalyzer())


    if ruby.available():
        analyzers.append(ruby.RubyAnalyzer())
    return analyzers


__all__ = [
    "Analyzer",
    "ElixirAnalyzer",
    "FileResult",
    "JavaAnalyzer",
    "KotlinAnalyzer",
    "Mount",
    "PLSQLAnalyzer",
    "PythonAnalyzer",
    "ScalaAnalyzer",


    "RubyAnalyzer",
    "default_analyzers",
]
