"""Architectural boundary tests enforcing clean separation between runtime `bhakti_agent/` and `bhakti_eval/`."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from bhakti_agent.schemas import GroundedAnswer, GroundedClaim, HydratedVerse
from bhakti_eval.contracts import ObservedAnswer, ObservedClaim, ObservedVerse

REPO_ROOT = Path(__file__).resolve().parent.parent


def _collect_imports(directory: Path) -> list[tuple[Path, str]]:
    found: list[tuple[Path, str]] = []
    for py_file in sorted(directory.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found.append((py_file, alias.name))
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.append((py_file, node.module))
    return found


def test_bhakti_eval_never_imports_bhakti_agent_adk_or_scripts() -> None:
    forbidden = ("bhakti_agent", "google.adk", "scripts")
    for py_file, mod in _collect_imports(REPO_ROOT / "bhakti_eval"):
        for bad in forbidden:
            assert mod != bad and not mod.startswith(f"{bad}."), (
                f"Boundary violation: {py_file.relative_to(REPO_ROOT)} imports forbidden module {mod!r}"
            )


def test_bhakti_agent_never_imports_bhakti_eval_and_legacy_evals_deleted() -> None:
    assert not (REPO_ROOT / "bhakti_agent" / "evals.py").exists()
    for py_file, mod in _collect_imports(REPO_ROOT / "bhakti_agent"):
        assert mod != "bhakti_eval" and not mod.startswith("bhakti_eval."), (
            f"Boundary violation: {py_file.relative_to(REPO_ROOT)} imports bhakti_eval ({mod!r})"
        )


def test_importing_bhakti_eval_in_fresh_process_does_not_load_runtime_or_adk() -> None:
    code = (
        "import sys, bhakti_eval; "
        "loaded = [m for m in sys.modules if m == 'bhakti_agent' or m.startswith('bhakti_agent.') "
        "or m == 'google.adk' or m.startswith('google.adk.')]; "
        "assert not loaded, f'Unexpected runtime modules loaded: {loaded}'"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr or res.stdout


def test_bhakti_agent_init_is_lazy_on_submodule_import() -> None:
    code = (
        "import sys; import bhakti_agent.schemas; "
        "assert 'bhakti_agent.agent' not in sys.modules, 'bhakti_agent/__init__.py eagerly imported agent.py!'"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr or res.stdout


def test_serving_dockerfile_excludes_bhakti_eval_source() -> None:
    df = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY bhakti_eval" not in df
    assert "rm -rf /app/bhakti_eval" in df


def test_wire_contract_field_parity_between_agent_schemas_and_eval_contracts() -> None:
    assert set(ObservedVerse.model_fields) == set(HydratedVerse.model_fields)
    assert set(ObservedClaim.model_fields) == set(GroundedClaim.model_fields)
    assert set(ObservedAnswer.model_fields) == set(GroundedAnswer.model_fields)
