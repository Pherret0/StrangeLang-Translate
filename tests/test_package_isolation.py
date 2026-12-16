"""AST package isolation & zero-gloss architectural guard tests for strangelang-translator."""

from __future__ import annotations

import ast
from pathlib import Path

from strangelang_translator.translation.generator import TranslationOutput
from strangelang_translator.translation.pipeline import DocumentTranslationResult
from strangelang_translator.web.schemas import TranslateResponse

_TRANSLATOR_SRC = Path(__file__).resolve().parents[1] / "src" / "strangelang_translator"


def test_translator_package_has_no_studio_or_cli_ui_imports():
    forbidden_roots = {"strangelang", "rich", "typer", "yaml"}
    offenders: list[str] = []

    for py_file in sorted(_TRANSLATOR_SRC.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root in forbidden_roots:
                        offenders.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                if root in forbidden_roots:
                    offenders.append(f"{py_file.name}: from {node.module} import ...")

    assert offenders == [], f"Forbidden Studio/CLI imports found in translator: {offenders}"


def test_translator_schemas_and_code_contain_zero_leipzig_gloss_logic():
    assert "gloss" not in TranslationOutput.model_fields
    assert "gloss" not in DocumentTranslationResult.model_fields
    assert "gloss" not in TranslateResponse.model_fields

    for py_file in sorted(_TRANSLATOR_SRC.rglob("*.py")):
        txt = py_file.read_text(encoding="utf-8").lower()
        assert "enablegloss" not in txt
        assert "include_gloss" not in txt
        assert "leipzig" not in txt


def test_translator_tests_have_no_studio_imports():
    tests_dir = Path(__file__).resolve().parent
    offenders: list[str] = []
    for py_file in sorted(tests_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".", 1)[0] == "strangelang":
                        offenders.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".", 1)[0] == "strangelang":
                    offenders.append(f"{py_file.name}: from {node.module} import ...")

    assert offenders == [], f"Standalone translator tests must not import strangelang: {offenders}"
