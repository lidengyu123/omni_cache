#!/usr/bin/env python3
r"""
MonkeyPatch Static Scanner (functions-only by default)
=====================================================

Scan a Python codebase to detect likely **monkey patching of third-party libraries**
without executing any code. By default it flags **only function monkey-patches**
(e.g., assigning a function/lambda/`functools.partial(...)` to an attribute of a
third-party module or class). Use `--all-assignments` to revert to the broader
behavior and flag *any* attribute write.

What it flags (default: functions only)
--------------------------------------
- Assignments like `requests.get = my_get`, `Session.request = patched`.
- Assignments like `requests.get = functools.partial(my_get, ...)`.
- `setattr(module_or_class, "name", <function-ish>)`.

What it does **not** do (by design)
-----------------------------------
- Execute or import your project or third-party code.
- Prove a target is *definitely* third-party; it uses strong heuristics.
- Track instance-level patching (`obj.attr = ...`) where `obj` type is unknown.
- Understand extremely dynamic constructs (`exec`/`eval`, sys.modules hacks, etc.).

Heuristic for identifying third-party targets
--------------------------------------------
1) Parse with `ast` and build an import alias table per file.
2) Classify imported top-level names as: **project**, **stdlib**, or **third_party**.
   - project: relative imports or packages found under the scanned root
   - stdlib: module appears in the interpreter's stdlib set
   - third_party: everything else
3) Flag writes if the base of the attribute resolves to an imported symbol
   classified as **third_party**.

Output
------
- Pretty text with a short summary, or
- JSONL (one JSON object per finding) via `--json` for tooling.

Usage
-----
    python monkeypatch_static_scanner.py /path/to/your/code \
        --exclude ".git,venv,.venv,build,dist" \
        --json > findings.jsonl

Common suppressions examples
----------------------------
    # Allow config-style toggles
    --allow-module-prefix torch.npu.config \
    --suppress-target-regex '^envs\.MODEL_EXTRA_CFG_PATH$'

Exit codes
----------
- 0: Ran successfully; no findings (or findings printed).
- 1: Ran successfully; findings were reported (useful for CI fail-on-findings).
- 2: CLI or internal error.

"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import sysconfig
import textwrap
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import pkgutil
from functools import lru_cache

# ---------------------------
# Utility: stdlib module set
# ---------------------------

@lru_cache(maxsize=1)
def _stdlib_top_level_names() -> Set[str]:
    """Return a set of top-level standard library module names for this interpreter.

    Strategy (in order):
    1) Prefer `sys.stdlib_module_names` (Python 3.10+).
    2) Fall back to scanning the interpreter's stdlib directory via `pkgutil`.
    3) Include builtin modules from `sys.builtin_module_names`.
    4) Add a few known internal helpers that shouldn't be treated as third-party.
    """
    names: Set[str] = set()

    # 1) sys.stdlib_module_names (if available)
    stdlib_names = getattr(sys, "stdlib_module_names", None)
    if stdlib_names:
        names.update(n.split(".")[0] for n in stdlib_names)

    # 2) Scan stdlib path as a fallback/best-effort addition
    try:
        stdlib_dir = sysconfig.get_paths().get("stdlib")
        if stdlib_dir:
            for mod in pkgutil.iter_modules([stdlib_dir]):
                names.add(mod.name.split(".")[0])
    except Exception:
        # Best effort; silently continue
        pass

    # 3) Builtins
    try:
        names.update(b.split(".")[0] for b in sys.builtin_module_names)
    except Exception:
        pass

    # 4) Common internal helpers not intended as third-party targets
    names.update({"_ast", "_imp", "_thread", "importlib"})
    return names

STDLIB_TOP = _stdlib_top_level_names()

# ---------------------------
# Project package detection
# ---------------------------

def detect_project_packages(root: Path) -> Set[str]:
    """Detect top-level *package* names under the project root.

    A top-level directory that contains an __init__.py is considered a package.
    Single files at root (e.g., foo.py) are also considered a module named 'foo'.
    """
    pkgs: Set[str] = set()
    for entry in root.iterdir():
        if entry.name.startswith('.'):
            continue
        if entry.is_dir():
            if (entry / "__init__.py").exists():
                pkgs.add(entry.name)
        elif entry.is_file() and entry.suffix == ".py":
            pkgs.add(entry.stem)
    return pkgs

# ---------------------------
# Import alias table
# ---------------------------

@dataclass
class ImportedSymbol:
    name: str                 # the local alias in this file (e.g., 'requests', 'Session')
    source: str               # the absolute module path of the import (e.g., 'requests', 'requests.sessions')
    import_kind: str          # 'import' or 'from'
    top_level: str            # top-level package (e.g., 'requests')
    classification: str       # 'project' | 'stdlib' | 'third_party' | 'unknown'

# ---------------------------
# AST visitor to find patches
# ---------------------------

@dataclass
class Finding:
    file: str
    line: int
    col: int
    kind: str                # 'assign' | 'setattr' | 'delattr'
    target: str              # textual target (e.g., 'requests.get', 'Session.request')
    import_alias: str        # base alias used in the file (e.g., 'requests', 'Session')
    imported_from: str       # e.g., 'requests', 'requests.sessions'
    classification: str      # 'third_party' | 'stdlib' | 'project' | 'unknown'
    confidence: str          # 'high' | 'medium' | 'low'
    code: str                # source line snippet
    rhs: Optional[str] = None  # normalized representation of the RHS value (if applicable)

class SuppressionRules:
    def __init__(self,
                 allow_module_prefixes: Optional[Set[str]] = None,
                 target_regexes: Optional[List[str]] = None,
                 suppress_config_writes: bool = True,
                 builtin_allowed_paths: Optional[Set[str]] = None,
                 filepath_regexes: Optional[List[str]] = None):
        import re
        self.allow_module_prefixes = allow_module_prefixes or set()
        self.suppress_config_writes = suppress_config_writes
        self._re_list = [re.compile(r) for r in (target_regexes or [])]
        self._file_re_list = [re.compile(r) for r in (filepath_regexes or [])]
        # A few well-known config namespaces that are intended to be set via assignment
        self.builtin_allowed_paths = builtin_allowed_paths or {"torch.npu.config", "tensorflow.config", "jax.config"}

    def is_allowed_target(self, dotted: str, value_node: Optional[ast.AST]) -> bool:
        """Return True if this target should be suppressed."""
        # Allow by module prefix (e.g., treat-as-project or explicitly allowed third party)
        top = dotted.split(".")[0]
        if any(top == p or dotted.startswith(p + ".") for p in self.allow_module_prefixes):
            return True

        # Regex-based suppression
        for r in self._re_list:
            if r.search(dotted):
                return True

        # Known config namespaces
        if self.suppress_config_writes:
            # e.g., torch.npu.config.allow_internal_format
            for ns in self.builtin_allowed_paths:
                if dotted == ns or dotted.startswith(ns + "."):
                    return True
            # Heuristic: anything *.config*.* with a literal RHS or uppercase final attr
            parts = dotted.split(".")
            if any(part == "config" or part.endswith("_config") for part in parts):
                last = parts[-1]
                if last.isupper():
                    return True
                if isinstance(value_node, ast.Constant) and isinstance(value_node.value, (bool, int, float, str)):
                    return True
        return False

    def is_file_suppressed(self, filename: str) -> bool:
        """Return True if the file path matches any suppression regex."""
        for r in self._file_re_list:
            if r.search(filename):
                return True
        return False

# Runtime knobs
RUNTIME_RULES: Optional[SuppressionRules] = None
ONLY_FUNCTIONS_MODE: bool = True  # default: report only function monkey-patches

class MonkeyPatchVisitor(ast.NodeVisitor):
    def __init__(self,
                 source: str,
                 aliases: Dict[str, ImportedSymbol],
                 filename: str,
                 rules: Optional[SuppressionRules] = None,
                 local_func_names: Optional[Set[str]] = None,
                 only_functions: bool = True):
        self.source_lines = source.splitlines()
        self.aliases = aliases
        self.filename = filename
        self.findings: List[Finding] = []
        self.rules = rules or SuppressionRules()
        self.local_func_names: Set[str] = local_func_names or set()
        self.only_functions = only_functions

    # --- helpers ---
    def _get_line(self, lineno: int) -> str:
        if 1 <= lineno <= len(self.source_lines):
            return self.source_lines[lineno - 1].rstrip("\n")
        return ""

    def _resolve_base_name(self, node: ast.AST) -> Optional[Tuple[str, str]]:
        """If node is Name or Attribute(...Name), return (base_name, dotted_attr)."""
        parts: List[str] = []
        cur = node
        base_name: Optional[str] = None
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            base_name = cur.id
        else:
            return None
        parts.reverse()
        dotted = ".".join([base_name] + parts)
        return base_name, dotted

    def _is_functools_partial(self, node: ast.Call) -> bool:
        # functools.partial(...): node.func could be Name('partial') or Attribute(Name('functools'), 'partial')
        f = node.func
        if isinstance(f, ast.Name):
            return f.id == 'partial'
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            return f.value.id == 'functools' and f.attr == 'partial'
        return False

    def _looks_function_like(self, value_node: Optional[ast.AST]) -> bool:
        """Heuristic: True iff RHS syntactically looks like a *function object*.
        Accept:
          - lambda ...
          - Name (e.g., my_get)  [may be external; we don't resolve type]
          - Attribute (e.g., mod.func)
          - functools.partial(...)
        Reject:
          - Constant literals (True, 1, "x", ...)
          - Calls other than functools.partial(...) (likely wrapping/instances)
        """
        if value_node is None:
            return False
        if isinstance(value_node, ast.Lambda):
            return True
        if isinstance(value_node, ast.Name):
            # ignore obvious constants like ALL_CAPS
            return not value_node.id.isupper()
        if isinstance(value_node, ast.Attribute):
            return True
        if isinstance(value_node, ast.Call):
            return self._is_functools_partial(value_node)
        return False

    def _value_repr(self, value_node: Optional[ast.AST]) -> Optional[str]:
        """Return a normalized string representation of the RHS for conflict detection.
        This avoids executing any code. It's a best-effort textual fingerprint.
        """
        if value_node is None:
            return None
        if isinstance(value_node, ast.Lambda):
            return "<lambda>"
        if isinstance(value_node, ast.Name):
            return value_node.id
        if isinstance(value_node, ast.Attribute):
            # build dotted name
            parts: List[str] = []
            cur: ast.AST = value_node
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                parts.append(cur.id)
            parts.reverse()
            return ".".join(parts)
        if isinstance(value_node, ast.Call):
            if self._is_functools_partial(value_node):
                # represent as 'functools.partial(<func-repr>)'
                inner = None
                if value_node.args:
                    inner = self._value_repr(value_node.args[0])
                return f"functools.partial({inner or '?'})"
            # other calls not considered function-like for conflicts
            return "<call>"
        # Fallback to generic type name
        return value_node.__class__.__name__

    def _record(self, *, node: ast.AST, kind: str, base: str, dotted: str, confidence: str, value_node: Optional[ast.AST] = None):
        if base not in self.aliases:
            return
        info = self.aliases[base]
        # Apply suppression rules before recording
        if self.rules.is_allowed_target(dotted, value_node):
            return
        # Suppress by file path if requested
        if self.rules.is_file_suppressed(self.filename):
            return
        # Enforce function-only mode if enabled
        if self.only_functions and kind in {"assign", "setattr"}:
            if not self._looks_function_like(value_node):
                return
        line = getattr(node, "lineno", 1)
        col = getattr(node, "col_offset", 0)
        snippet = self._get_line(line)
        rhs_repr = self._value_repr(value_node)
        self.findings.append(
            Finding(
                file=self.filename,
                line=line,
                col=col,
                kind=kind,
                target=dotted,
                import_alias=base,
                imported_from=info.source,
                classification=info.classification,
                confidence=confidence,
                code=snippet,
                rhs=rhs_repr,
            )
        )

    # --- assignment like: mod.attr = ... ---
    def visit_Assign(self, node: ast.Assign) -> None:
        for tgt in node.targets:
            if isinstance(tgt, ast.Attribute):
                resolved = self._resolve_base_name(tgt)
                if resolved:
                    base, dotted = resolved
                    if base in self.aliases:
                        conf = "high" if self.aliases[base].import_kind == "import" else "medium"
                        self._record(node=node, kind="assign", base=base, dotted=dotted, confidence=conf, value_node=node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        tgt = node.target
        if isinstance(tgt, ast.Attribute):
            resolved = self._resolve_base_name(tgt)
            if resolved:
                base, dotted = resolved
                if base in self.aliases:
                    conf = "high" if self.aliases[base].import_kind == "import" else "medium"
                    self._record(node=node, kind="assign", base=base, dotted=dotted, confidence=conf, value_node=getattr(node, "value", None))
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        tgt = node.target
        if isinstance(tgt, ast.Attribute):
            resolved = self._resolve_base_name(tgt)
            if resolved:
                base, dotted = resolved
                if base in self.aliases:
                    conf = "high" if self.aliases[base].import_kind == "import" else "medium"
                    # AugAssign has no direct RHS function object; treat as non-function
                    self._record(node=node, kind="assign", base=base, dotted=dotted, confidence=conf, value_node=None)
        self.generic_visit(node)

    # --- setattr/delattr calls ---
    def visit_Call(self, node: ast.Call) -> None:
        func_name = None
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            func_name = node.func.attr

        if func_name in {"setattr", "delattr"}:
            if node.args:
                first = node.args[0]
                if isinstance(first, (ast.Attribute, ast.Name)):
                    resolved = self._resolve_base_name(first)
                    if resolved:
                        base, dotted = resolved
                        if base in self.aliases:
                            conf = "high"
                            value_node: Optional[ast.AST] = None
                            if func_name == "setattr" and len(node.args) >= 3:
                                value_node = node.args[2]
                            self._record(node=node, kind=func_name, base=base, dotted=dotted, confidence=conf, value_node=value_node)
        self.generic_visit(node)

# ---------------------------
# File analysis
# ---------------------------

def classify_top_level(top: str, project_pkgs: Set[str]) -> str:
    if top in project_pkgs:
        return "project"
    if top in STDLIB_TOP:
        return "stdlib"
    # Heuristic: some ubiquitous test helpers should be treated as third-party (pytest, hypothesis)
    return "third_party"


def build_alias_table(tree: ast.AST, project_pkgs: Set[str]) -> Dict[str, ImportedSymbol]:
    aliases: Dict[str, ImportedSymbol] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            # import pkg [as alias], import pkg.sub as x
            for alias in node.names:
                mod = alias.name
                top = mod.split(".")[0]
                local = alias.asname or top  # local name is alias or top package name
                classification = classify_top_level(top, project_pkgs)
                aliases[local] = ImportedSymbol(
                    name=local,
                    source=mod,
                    import_kind="import",
                    top_level=top,
                    classification=classification,
                )
        elif isinstance(node, ast.ImportFrom):
            # from pkg.sub import A as B
            if node.level and node.level > 0:
                # relative import -> project
                continue
            mod = node.module or ""
            top = mod.split(".")[0] if mod else ""
            base_class = classify_top_level(top, project_pkgs) if top else "unknown"
            for alias in node.names:
                local = alias.asname or alias.name
                source = f"{mod}.{alias.name}" if mod else alias.name
                # from-import could be a submodule or an attribute; confidence a bit lower
                aliases[local] = ImportedSymbol(
                    name=local,
                    source=source,
                    import_kind="from",
                    top_level=top or alias.name.split(".")[0],
                    classification=base_class if base_class != "unknown" else classify_top_level(local.split(".")[0], project_pkgs),
                )
    return aliases


def _collect_local_functions(tree: ast.AST) -> Set[str]:
    names: Set[str] = set()
    if isinstance(tree, ast.Module):
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(node.name)
    return names


def analyze_file(path: Path, project_pkgs: Set[str]) -> Tuple[List[Finding], Optional[str]]:
    try:
        source = path.read_text(encoding="utf-8")
    except Exception as e:
        return [], f"Failed to read {path}: {e}"

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as e:
        return [], f"SyntaxError in {path}: line {e.lineno}: {e.msg}"

    aliases = build_alias_table(tree, project_pkgs)
    visitor = MonkeyPatchVisitor(
        source,
        aliases,
        str(path),
        rules=RUNTIME_RULES,
        local_func_names=_collect_local_functions(tree),
        only_functions=ONLY_FUNCTIONS_MODE,
    )
    visitor.visit(tree)

    # Keep only third-party findings by default; others available behind a flag if needed
    third_party_findings = [f for f in visitor.findings if f.classification == "third_party"]
    return third_party_findings, None

# ---------------------------
# Conflict detection
# ---------------------------

def detect_conflicts(findings: List[Finding]) -> List[Dict[str, object]]:
    """Detect conflicting monkey patches: same target assigned to different RHS.

    Returns a list of conflict dicts with keys:
      - target: the dotted target name
      - files: sorted set of file paths involved
      - variants: sorted set of distinct RHS representations observed (excluding None)
      - occurrences: list of (file, line, rhs) for each finding
    """
    by_target: Dict[str, List[Finding]] = {}
    for f in findings:
        if f.kind in {"assign", "setattr"}:
            by_target.setdefault(f.target, []).append(f)

    conflicts: List[Dict[str, object]] = []
    for target, group in by_target.items():
        rhs_set: Set[str] = set()
        for f in group:
            if f.rhs:
                rhs_set.add(f.rhs)
        if len(rhs_set) > 1:
            conflicts.append({
                "target": target,
                "files": sorted({g.file for g in group}),
                "variants": sorted(rhs_set),
                "occurrences": [(g.file, g.line, g.rhs) for g in group],
            })
    return conflicts

# ---------------------------
# Directory walking & CLI
# ---------------------------

def iter_python_files(root: Path, exclude: Set[str]) -> List[Path]:
    files: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        # prune excluded directories early
        dirnames[:] = [d for d in dirnames if d not in exclude and not d.startswith('.')]
        for fn in filenames:
            if fn.endswith('.py') and not fn.startswith('.'):
                files.append(Path(dirpath) / fn)
    return files


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="Detect likely monkey-patches to third-party modules/classes without executing code.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("paths", nargs="+", help="One or more directories/files to scan")
    p.add_argument("--exclude", default=".git,venv,.venv,build,dist,__pycache__",
                   help="Comma-separated directory names to exclude (exact matches)")
    p.add_argument("--json", action="store_true", help="Emit JSONL (one object per finding)")
    p.add_argument("--report-conflicts", action="store_true", help="Analyze and print conflicting patches (same target set to different RHS)")
    p.add_argument("--include-stdlib", action="store_true", help="Also report stdlib patches (off by default)")
    p.add_argument("--include-project", action="store_true", help="Also report project patches (off by default)")

    # Suppression/allowlist knobs
    p.add_argument("--treat-as-project", dest="treat_as_project", default="",
                   help="Comma-separated top-level names to treat as project (never flag)")
    p.add_argument("--allow-module-prefix", default="",
                   help="Comma-separated module prefixes to ignore (e.g., torch.npu.config)")
    p.add_argument("--suppress-target-regex", action="append", default=[],
                   help="Regex to suppress specific dotted targets; may be passed multiple times")
    p.add_argument("--suppress-filepath-regex", action="append", default=[],
                   help="Regex to suppress findings by file path; may be passed multiple times")
    p.add_argument("--no-config-suppress", action="store_true",
                   help="By default, writes to *.config*.* with literal RHS or UPPERCASE names are ignored; disable this to be strict")

    # Function-only vs all-assignments toggle
    p.add_argument("--all-assignments", action="store_true",
                   help="Report any attribute assignment (not only function patches)")

    args = p.parse_args(argv)

    # Build suppression rules from CLI
    allow_prefixes: Set[str] = set()
    for blob in [args.treat_as_project or "", args.allow_module_prefix or ""]:
        if blob:
            allow_prefixes.update({s.strip() for s in blob.split(',') if s.strip()})
    target_regexes: List[str] = list(args.suppress_target_regex or [])
    filepath_regexes: List[str] = list(args.suppress_filepath_regex or [])

    global RUNTIME_RULES, ONLY_FUNCTIONS_MODE
    RUNTIME_RULES = SuppressionRules(
        allow_module_prefixes=allow_prefixes,
        target_regexes=target_regexes,
        suppress_config_writes=not args.no_config_suppress,
        filepath_regexes=filepath_regexes,
    )
    ONLY_FUNCTIONS_MODE = not args.all_assignments

    exclude = set(e.strip() for e in args.exclude.split(',') if e.strip())

    # Determine project root and packages for classification
    # If multiple paths are provided, choose their common parent.
    input_paths = [Path(pth).resolve() for pth in args.paths]
    common_root = Path(os.path.commonpath([str(p) if p.is_dir() else str(p.parent) for p in input_paths]))
    project_pkgs = detect_project_packages(common_root)

    all_files: List[Path] = []
    for pth in input_paths:
        if pth.is_dir():
            all_files.extend(iter_python_files(pth, exclude))
        elif pth.is_file() and pth.suffix == ".py":
            all_files.append(pth)

    findings: List[Finding] = []
    errors: List[str] = []

    for f in sorted(all_files):
        fnds, err = analyze_file(f, project_pkgs)
        if err:
            errors.append(err)
        findings.extend(fnds)

    # Optionally include stdlib/project based on flags
    if args.include_stdlib or args.include_project:
        extra: List[Finding] = []
        for f in sorted(all_files):
            try:
                source = f.read_text(encoding="utf-8")
                tree = ast.parse(source, filename=str(f))
            except Exception:
                continue
            aliases = build_alias_table(tree, project_pkgs)
            vis = MonkeyPatchVisitor(
                source, aliases, str(f),
                rules=RUNTIME_RULES,
                local_func_names=_collect_local_functions(tree),
                only_functions=ONLY_FUNCTIONS_MODE,
            )
            vis.visit(tree)
            for it in vis.findings:
                if args.include_stdlib and it.classification == "stdlib":
                    extra.append(it)
                if args.include_project and it.classification == "project":
                    extra.append(it)
        findings.extend(extra)

    if args.json:
        for f in findings:
            print(json.dumps(asdict(f), ensure_ascii=False))
    else:
        if errors:
            print("\n".join(errors), file=sys.stderr)
        if not findings:
            print("No monkey-patches to third-party modules/classes detected.")
        else:
            print(f"Detected {len(findings)} potential monkey-patch(es) to third-party code:\n")
            for i, f in enumerate(findings, 1):
                header = f"[{i}] {f.file}:{f.line}:{f.col}  ({f.kind}, {f.confidence} confidence)"
                details = textwrap.dedent(f"""
                    target        : {f.target}
                    import alias  : {f.import_alias}
                    imported from : {f.imported_from}
                    classification: {f.classification}
                    rhs           : {f.rhs}
                    code          : {f.code.strip()}
                """)
                print(header)
                print(details)

            if args.report_conflicts:
                conflicts = detect_conflicts(findings)
                if conflicts:
                    print("\nDetected conflicting monkey patches:\n")
                    for j, c in enumerate(conflicts, 1):
                        print(f"(C{j}) target: {c['target']}")
                        print(f"  variants: {', '.join(c['variants'])}")
                        print("  occurrences:")
                        for (fp, ln, rhs) in c["occurrences"]:
                            print(f"    - {fp}:{ln}  rhs={rhs}")
                else:
                    print("\nNo conflicts detected among reported findings.")

    # Exit with 1 if findings exist (useful for CI)
    return 1 if findings else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        sys.exit(130)