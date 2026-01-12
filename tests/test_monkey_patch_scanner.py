import sys
import os
import types
import importlib.util
from pathlib import Path
import textwrap

import pytest


def load_scanner_module(project_root: Path):
    """Dynamically load tools/build/monkey_patch_scanner.py as a module for testing."""
    module_path = project_root / "tools" / "build" / "monkey_patch_scanner.py"
    spec = importlib.util.spec_from_file_location("monkey_patch_scanner", module_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader, "Failed to create import spec for monkey_patch_scanner"
    # Ensure module is visible to runtime (dataclasses looks up cls.__module__ in sys.modules)
    sys.modules[spec.name] = mod  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod


@pytest.fixture(scope="module")
def scanner(pytestconfig):
    project_root = Path(pytestconfig.invocation_params.dir).resolve()
    return load_scanner_module(project_root)


def write_file(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content), encoding="utf-8")


def test_detect_project_packages_and_classify_top(scanner, tmp_path: Path):
    # Create a fake project layout
    write_file(tmp_path / "mypkg" / "__init__.py", "# pkg")
    write_file(tmp_path / "single.py", "# module")

    pkgs = scanner.detect_project_packages(tmp_path)
    assert "mypkg" in pkgs
    assert "single" in pkgs

    # classify_top_level
    assert scanner.classify_top_level("mypkg", pkgs) == "project"
    assert scanner.classify_top_level("os", pkgs) == "stdlib"
    assert scanner.classify_top_level("requests", pkgs) == "third_party"


def test_build_alias_table_classification(scanner, tmp_path: Path):
    source = """
    import os
    import requests as r
    from requests.sessions import Session as Sess
    from json import dumps
    from .local import thing  # relative import should be skipped as project in alias build
    """
    p = tmp_path / "mod.py"
    write_file(p, source)

    import ast
    tree = ast.parse(p.read_text(encoding="utf-8"))
    pkgs = {"local"}  # pretend 'local' is project
    aliases = scanner.build_alias_table(tree, pkgs)

    assert "os" in aliases and aliases["os"].classification == "stdlib"
    assert "r" in aliases and aliases["r"].top_level == "requests" and aliases["r"].classification == "third_party"
    assert "Sess" in aliases and aliases["Sess"].import_kind == "from"
    assert "dumps" in aliases and aliases["dumps"].classification == "stdlib"
    # Relative import doesn't create alias entries in current implementation
    assert "thing" not in aliases


def test_monkey_patch_detection_only_functions(scanner, tmp_path: Path):
    # Construct a file that patches third-party requests
    source = """
    import requests

    # Should be detected (lambda is function-like)
    requests.get = lambda url: url

    # Should NOT be detected in only-functions mode (constant)
    requests.timeout = 10

    # Should be detected: functools.partial style
    import functools
    def my_get(x):
        return x
    requests.fetch = functools.partial(my_get, 1)

    # setattr with function-like value
    setattr(requests, "head", my_get)

    # delattr should always be recorded (not value-based)
    delattr(requests, "obsolete")
    """
    p = tmp_path / "m.py"
    write_file(p, source)

    pkgs = set()  # no project pkgs here
    findings, err = scanner.analyze_file(p, pkgs)
    assert err is None

    kinds = {(f.kind, f.target) for f in findings}

    assert ("assign", "requests.get") in kinds
    assert ("assign", "requests.fetch") in kinds
    assert ("setattr", "requests") in { (k, t.split(".")[0]) for (k, t) in kinds }, "setattr base should be requests"
    assert ("delattr", "requests") in { (k, t.split(".")[0]) for (k, t) in kinds }

    # Ensure the constant assignment was filtered out
    assert not any(f.target.endswith("timeout") for f in findings)

    # All findings should be third_party by default
    assert all(f.classification == "third_party" for f in findings)


def test_config_suppression_rules(scanner, tmp_path: Path):
    source = """
    import torch
    # Known config path with literal value should be suppressed
    torch.npu.config.ENABLE_SOMETHING = True

    # Generic *.config* with uppercase last part suppressed
    torch.npu.config.ALLOW = 1

    # But function-like assignment under config should be suppressed too by default
    torch.npu.config.hook = lambda x: x
    """
    p = tmp_path / "cfg.py"
    write_file(p, source)

    pkgs = set()
    findings, err = scanner.analyze_file(p, pkgs)
    assert err is None
    # No findings expected due to suppression
    assert findings == []


def test_allow_module_prefix_suppresses(scanner, tmp_path: Path):
    # Re-load module to set runtime rules manually without touching CLI
    mod = scanner
    # Set a rule to allow/suppress anything under 'requests'
    mod.RUNTIME_RULES = mod.SuppressionRules(allow_module_prefixes={"requests"})
    try:
        source = """
        import requests
        requests.get = lambda x: x
        """
        p = tmp_path / "a.py"
        write_file(p, source)
        findings, err = mod.analyze_file(p, set())
        assert err is None
        assert findings == []
    finally:
        # Reset rules to default for isolation
        mod.RUNTIME_RULES = None


def test_conflict_detection(scanner, tmp_path: Path):
    # Create two files that patch the same target to different RHS
    p1 = tmp_path / "a.py"
    write_file(p1, """
    import requests
    def f1(x):
        return x
    requests.get = f1
    """)

    p2 = tmp_path / "b.py"
    write_file(p2, """
    import requests
    def f2(x):
        return x
    requests.get = f2
    """)

    f1_findings, err1 = scanner.analyze_file(p1, set())
    f2_findings, err2 = scanner.analyze_file(p2, set())
    assert err1 is None and err2 is None
    all_findings = f1_findings + f2_findings

    # Ensure both assignments detected
    assert sum(1 for f in all_findings if f.target == "requests.get") == 2

    # Detect conflicts
    conflicts = scanner.detect_conflicts(all_findings)
    assert conflicts, "Expected conflict for requests.get"
    # Verify conflict structure
    c = next(c for c in conflicts if c["target"] == "requests.get")
    assert set(c["variants"]) == {"f1", "f2"}
    files = set(c["files"])  # should include both files
    assert any(str(p1) in fp for fp in files) and any(str(p2) in fp for fp in files)


def test_iter_python_files_and_exclude(scanner, tmp_path: Path):
    write_file(tmp_path / "good.py", "x=1")
    write_file(tmp_path / ".hidden.py", "x=1")
    write_file(tmp_path / "sub" / "bad.py", "x=1")
    (tmp_path / "__pycache__").mkdir(exist_ok=True)
    write_file(tmp_path / "__pycache__" / "cached.py", "x=1")

    files = scanner.iter_python_files(tmp_path, exclude={"__pycache__", "sub"})
    names = sorted(p.name for p in files)
    assert names == ["good.py"], f"Unexpected files found: {names}"


def test_analyze_file_handles_syntax_error(scanner, tmp_path: Path):
    p = tmp_path / "broken.py"
    write_file(p, "def x(:\n    pass\n")

    findings, err = scanner.analyze_file(p, set())
    assert findings == []
    assert err and "SyntaxError" in err


def test_suppress_filepath_regex(scanner, tmp_path: Path):
    # Place file under a path containing 'pangu' and ensure matches are suppressed
    target_dir = tmp_path / "omni" / "models" / "pangu" / "sub"
    p = target_dir / "file.py"
    write_file(p, """
    import requests
    requests.get = lambda x: x
    """)

    # Without suppression, we should get a finding
    findings, err = scanner.analyze_file(p, set())
    assert err is None
    assert any(f.target == "requests.get" for f in findings)

    # With filepath suppression matching 'pangu', findings should be filtered out
    mod = scanner
    mod.RUNTIME_RULES = mod.SuppressionRules(filepath_regexes=["pangu"])  # match path
    try:
        suppressed_findings, err2 = mod.analyze_file(p, set())
        assert err2 is None
        assert suppressed_findings == []
    finally:
        mod.RUNTIME_RULES = None
