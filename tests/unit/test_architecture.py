"""Architecture boundary & hygiene tests enforcing the Library-First contract."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "src" / "mmBert_router" / "core"

FORBIDDEN_CORE_IMPORTS = {
    "fastapi",
    "starlette",
    "uvicorn",
    "pydantic",
    "torch",
    "transformers",
    "mmBert",
    "safetensors",
    "sqlite3",
    "httpx",
    "numpy",
    "sklearn",
}


def test_core_domain_has_no_forbidden_imports() -> None:
    """Core domain modules must never import web, ML, or DB frameworks."""
    violations: list[str] = []
    for py_file in sorted(CORE_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_CORE_IMPORTS:
                        violations.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_CORE_IMPORTS:
                    violations.append(f"{py_file.name}: from {node.module} import ...")
    assert not violations, "Library-First boundary violated:\n" + "\n".join(violations)


def test_core_imports_cleanly() -> None:
    import mmBert_router.core.arbiter
    import mmBert_router.core.backend
    import mmBert_router.core.cache
    import mmBert_router.core.domain
    import mmBert_router.core.normalizer
    import mmBert_router.core.policy
    import mmBert_router.core.router
    import mmBert_router.core.rules
    import mmBert_router.core.stub_backend

    assert mmBert_router.core.domain.TAXONOMY_VERSION == "1.0.0"
