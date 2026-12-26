#!/usr/bin/env python3
"""Validate domain metadata, layout shape, and import boundaries.

Mirrors the Agentic-Friendly-Framework `validate-domains.js` and
`check-boundaries.js` checks using Python's stdlib `ast` module.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

DEPLOYMENT_MODES = frozenset({"local", "network", "embedded"})
EXCLUDED_DIRS = frozenset(
    {
        "node_modules",
        ".git",
        "dist",
        "build",
        "__pycache__",
        ".venv",
        "venv",
        ".next",
        "coverage",
        "target",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
    }
)
OPTIONAL_DIRS = ("entities", "repositories", "infrastructure")
RECOMMENDED_DIRS = ("tests",)
ADAPTER_DIR_NAMES = ("clients", "mcp", "mcp-server", "mcp_server")
ADAPTER_FILES = (
    "src/virtual_keyboard/cli.py",
    "src/virtual_keyboard/app.py",
    "src/virtual_keyboard/config.py",
)
WRAPPER_PREFIXES = frozenset({"services", "domains", "src", "lib"})


@dataclass
class Issue:
    level: str  # "error" or "warn"
    message: str


@dataclass
class DomainInfo:
    name: str
    path: Path
    meta: dict[str, object] | None = None
    deps: list[str] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)


@dataclass
class BoundaryViolation:
    owner: str
    file: str
    detail: str


@dataclass
class ValidationReport:
    root: Path
    domains: list[DomainInfo]
    adapter_targets: list[str]
    violations: list[BoundaryViolation]

    @property
    def error_count(self) -> int:
        return sum(1 for d in self.domains for i in d.issues if i.level == "error")

    @property
    def warn_count(self) -> int:
        return sum(1 for d in self.domains for i in d.issues if i.level == "warn")

    @property
    def ok(self) -> bool:
        return self.error_count == 0 and len(self.violations) == 0


def _discover_domain_dirs(root: Path) -> list[Path]:
    domains_dir = root / "domains"
    if domains_dir.is_dir():
        return sorted(
            p for p in domains_dir.iterdir() if p.is_dir() and p.name not in EXCLUDED_DIRS
        )
    found: list[Path] = []
    _walk_for_metadata(root, found, 0)
    return sorted(found)


def _walk_for_metadata(directory: Path, out: list[Path], depth: int) -> None:
    if depth > 4 or not directory.is_dir():
        return
    try:
        entries = sorted(directory.iterdir(), key=lambda p: p.name)
    except OSError:
        return
    for entry in entries:
        if not entry.is_dir() or entry.name in EXCLUDED_DIRS:
            continue
        if (entry / "metadata.json").is_file():
            out.append(entry)
        else:
            _walk_for_metadata(entry, out, depth + 1)


def _extract_dependency_names(deps: object) -> list[str]:
    names: list[str] = []
    if isinstance(deps, list):
        for item in deps:
            if isinstance(item, str) and item:
                names.append(item)
            elif isinstance(item, dict) and isinstance(item.get("domain"), str):
                domain = item["domain"]
                if domain:
                    names.append(domain)
    elif isinstance(deps, dict):
        names.extend(str(k) for k in deps if str(k))
    return names


def _validate_metadata(domain: DomainInfo, meta: dict[str, object]) -> None:
    dir_name = domain.path.name
    name = meta.get("name")
    if not isinstance(name, str) or not name:
        domain.issues.append(
            Issue("error", 'metadata.json: "name" is required and must be a non-empty string')
        )
    else:
        domain.name = name
        if name != dir_name:
            domain.issues.append(
                Issue(
                    "warn",
                    f'metadata.name "{name}" does not match directory name "{dir_name}"',
                )
            )

    version = meta.get("version")
    if not isinstance(version, str) or not version:
        domain.issues.append(
            Issue("error", 'metadata.json: "version" is required and must be a non-empty string')
        )

    deployment = meta.get("deployment")
    mode = deployment.get("mode") if isinstance(deployment, dict) else None
    if mode is None:
        domain.issues.append(Issue("error", 'metadata.json: "deployment.mode" is required'))
    elif mode not in DEPLOYMENT_MODES:
        allowed = ", ".join(sorted(DEPLOYMENT_MODES))
        domain.issues.append(
            Issue("error", f'metadata.json: deployment.mode "{mode}" is not one of {allowed}')
        )

    exports = meta.get("exports")
    if exports is None:
        domain.issues.append(Issue("error", 'metadata.json: "exports" is required'))
    elif not isinstance(exports, dict):
        domain.issues.append(
            Issue(
                "error",
                'metadata.json: "exports" must be an object ({ commands, queries, events })',
            )
        )
    else:
        for key in ("commands", "queries", "events"):
            value = exports.get(key)
            if value is None:
                continue
            if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
                domain.issues.append(
                    Issue("error", f"metadata.json: exports.{key} must be an array of strings")
                )

    if "dependencies" in meta:
        domain.deps = _extract_dependency_names(meta["dependencies"])


def _is_dir_empty(path: Path) -> bool:
    return not any(child.name != "__pycache__" for child in path.iterdir())


def _validate_shape(domain: DomainInfo) -> None:
    api_dir = domain.path / "api"
    legacy_api = domain.path / "app" / "api"
    if not api_dir.is_dir():
        if legacy_api.is_dir():
            domain.issues.append(
                Issue(
                    "error",
                    "missing api/ at the domain root — found app/api/ instead. "
                    "Canonical layout has no app/ wrapper.",
                )
            )
        else:
            domain.issues.append(
                Issue(
                    "error",
                    "missing required api/ directory at the domain root "
                    "(the only cross-boundary surface).",
                )
            )

    for opt in OPTIONAL_DIRS:
        opt_dir = domain.path / opt
        legacy_opt = domain.path / "app" / opt
        if opt_dir.is_dir():
            if _is_dir_empty(opt_dir):
                domain.issues.append(
                    Issue("warn", f"empty optional {opt}/ directory (omit until needed)")
                )
        elif legacy_opt.is_dir():
            domain.issues.append(
                Issue("warn", f"missing {opt}/ at the domain root — found app/{opt}/ instead")
            )

    for rec in RECOMMENDED_DIRS:
        rec_dir = domain.path / rec
        legacy_rec = domain.path / "app" / rec
        if not rec_dir.is_dir():
            if legacy_rec.is_dir():
                domain.issues.append(
                    Issue("warn", f"missing {rec}/ at the domain root — found app/{rec}/ instead")
                )
            else:
                domain.issues.append(Issue("warn", f"missing recommended {rec}/ directory"))


def _collect_py_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix == ".py" else []
    if not path.is_dir():
        return []
    files: list[Path] = []
    for entry in sorted(path.iterdir(), key=lambda p: p.name):
        if entry.is_dir():
            if entry.name in EXCLUDED_DIRS:
                continue
            files.extend(_collect_py_files(entry))
        elif entry.is_file() and entry.suffix == ".py":
            files.append(entry)
    return files


def _classify_segments(
    segments: list[str], self_name: str | None, by_name: dict[str, Path]
) -> str | None:
    if not segments:
        return None
    segs = list(segments)
    if len(segs) >= 2 and segs[1] in by_name and (
        segs[0] in WRAPPER_PREFIXES or segs[0] not in by_name
    ):
        segs = segs[1:]
    target = segs[0]
    if target not in by_name or target == self_name:
        return None
    subpath = segs[1] if len(segs) > 1 else None
    if subpath == "api":
        return None
    reached = f"{target}/{subpath or '…'}"
    return f'imports "{target}" without going through its api/ — reached "{reached}"'


def _classify_path(
    target_path: Path, self_name: str | None, by_name: dict[str, Path]
) -> str | None:
    resolved = target_path.resolve()
    for name, domain_dir in by_name.items():
        if name == self_name:
            continue
        domain_resolved = domain_dir.resolve()
        if resolved == domain_resolved or domain_resolved in resolved.parents:
            rel_parts = resolved.relative_to(domain_resolved).parts
            first = rel_parts[0] if rel_parts else ""
            if first != "api":
                return f'relative import reaches "{name}/{first or "…"}" (not "{name}/api")'
            return None
    return None


def _check_file_imports(
    file_path: Path,
    root: Path,
    owner: str,
    self_name: str | None,
    by_name: dict[str, Path],
) -> list[BoundaryViolation]:
    try:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))
    except (OSError, SyntaxError) as exc:
        rel = _rel_path(root, file_path)
        return [BoundaryViolation(owner, rel, f"failed to parse Python file: {exc}")]

    violations: list[BoundaryViolation] = []
    rel = _rel_path(root, file_path)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                segs = [p for p in alias.name.split(".") if p]
                detail = _classify_segments(segs, self_name, by_name)
                if detail:
                    violations.append(
                        BoundaryViolation(owner, rel, f"{detail} (line {node.lineno})")
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base_dir = file_path.parent
                for _ in range(node.level - 1):
                    base_dir = base_dir.parent
                module_parts = [p for p in (node.module or "").split(".") if p]
                module_path = base_dir.joinpath(*module_parts)
                if node.module:
                    detail = _classify_path(module_path, self_name, by_name)
                    if detail and not (
                        len(module_parts) == 1
                        and module_path.resolve() in {d.resolve() for d in by_name.values()}
                        and all(alias.name == "api" for alias in node.names)
                    ):
                        violations.append(
                            BoundaryViolation(owner, rel, f"{detail} (line {node.lineno})")
                        )
                    elif module_path.resolve() in {d.resolve() for d in by_name.values()}:
                        for alias in node.names:
                            if alias.name != "api":
                                sub = _classify_path(module_path / alias.name, self_name, by_name)
                                if sub:
                                    violations.append(
                                        BoundaryViolation(owner, rel, f"{sub} (line {node.lineno})")
                                    )
                else:
                    for alias in node.names:
                        if alias.name == "*":
                            detail = _classify_path(base_dir, self_name, by_name)
                        else:
                            detail = _classify_path(base_dir / alias.name, self_name, by_name)
                        if detail:
                            violations.append(
                                BoundaryViolation(owner, rel, f"{detail} (line {node.lineno})")
                            )
            else:
                mod_segs = [p for p in (node.module or "").split(".") if p]
                for alias in node.names:
                    combined = [*mod_segs, alias.name] if alias.name != "*" else mod_segs
                    detail = _classify_segments(combined, self_name, by_name)
                    if detail:
                        violations.append(
                            BoundaryViolation(owner, rel, f"{detail} (line {node.lineno})")
                        )
    return violations


def _rel_path(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def validate_project(root: Path) -> ValidationReport:
    root = root.resolve()
    domain_dirs = _discover_domain_dirs(root)
    domains: list[DomainInfo] = []
    known_names: set[str] = set()

    for d_dir in domain_dirs:
        info = DomainInfo(name=d_dir.name, path=d_dir)
        meta_path = d_dir / "metadata.json"
        if not meta_path.is_file():
            info.issues.append(Issue("error", "missing metadata.json"))
        else:
            try:
                parsed = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                info.issues.append(Issue("error", f"metadata.json is not valid JSON ({exc})"))
            else:
                if not isinstance(parsed, dict):
                    info.issues.append(Issue("error", "metadata.json must be a JSON object"))
                else:
                    info.meta = parsed
                    _validate_metadata(info, parsed)
                    if info.meta.get("name"):
                        known_names.add(info.name)
        _validate_shape(info)
        domains.append(info)

    for info in domains:
        for dep in info.deps:
            if dep not in known_names:
                info.issues.append(
                    Issue("error", f'dependency "{dep}" is not declared by any discovered domain')
                )

    by_name = {d.name: d.path for d in domains}
    violations: list[BoundaryViolation] = []

    for info in domains:
        for py_file in _collect_py_files(info.path):
            violations.extend(
                _check_file_imports(py_file, root, info.name, info.name, by_name)
            )

    adapter_paths: list[Path] = []
    for name in ADAPTER_DIR_NAMES:
        candidate = root / name
        if candidate.is_dir():
            adapter_paths.append(candidate)
    for rel_file in ADAPTER_FILES:
        candidate = root / rel_file
        if candidate.is_file():
            adapter_paths.append(candidate)

    for adapter in adapter_paths:
        label = f"{_rel_path(root, adapter)} (adapter)"
        for py_file in _collect_py_files(adapter):
            violations.extend(_check_file_imports(py_file, root, label, None, by_name))

    return ValidationReport(
        root=root,
        domains=domains,
        adapter_targets=[_rel_path(root, p) for p in adapter_paths],
        violations=violations,
    )


def format_report(report: ValidationReport) -> str:
    lines = [
        "validate-architecture report",
        f"root: {report.root}",
        f"domains found: {len(report.domains)}",
    ]
    if report.adapter_targets:
        lines.append(f"adapters checked: {', '.join(report.adapter_targets)}")
    lines.append("")

    if not report.domains:
        lines.append(
            "No domain packages found yet (expected metadata.json under src/virtual_keyboard/<d>/ "
            "or domains/<d>/). Nothing to fail."
        )
    else:
        for domain in report.domains:
            errs = [i for i in domain.issues if i.level == "error"]
            warns = [i for i in domain.issues if i.level == "warn"]
            if not errs and not warns:
                lines.append(f"PASS  {domain.name}")
            elif not errs:
                lines.append(f"WARN  {domain.name}  ({len(warns)} warning(s))")
                for issue in domain.issues:
                    lines.append(f"  ! [warn] {issue.message}")
            else:
                lines.append(
                    f"FAIL  {domain.name}  ({len(errs)} error(s), {len(warns)} warning(s))"
                )
                for issue in domain.issues:
                    marker = "x" if issue.level == "error" else "!"
                    lines.append(f"  {marker} [{issue.level}] {issue.message}")
        lines.append("")

    if not report.violations:
        lines.append("PASS  no cross-domain internal imports")
    else:
        for v in report.violations:
            lines.append(f"FAIL  {v.owner}  {v.file}")
            lines.append(f"  x [boundary] {v.detail}")

    lines.append("")
    lines.append(
        f"summary: {len(report.domains)} domain(s), {report.error_count} error(s), "
        f"{report.warn_count} warning(s), {len(report.violations)} boundary violation(s)"
    )
    return "\n".join(lines)


def _write_meta(domain_dir: Path, payload: dict[str, object]) -> None:
    domain_dir.mkdir(parents=True, exist_ok=True)
    (domain_dir / "metadata.json").write_text(json.dumps(payload), encoding="utf-8")


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="vk-arch-selftest-") as tmp:
        root = Path(tmp)
        pkg = root / "src" / "virtual_keyboard"

        # Case 1: valid 2-domain project importing only through api/
        alpha = pkg / "alpha"
        beta = pkg / "beta"
        _write_meta(
            alpha,
            {
                "name": "alpha",
                "version": "1.0.0",
                "deployment": {"mode": "embedded"},
                "exports": {"commands": [], "queries": ["get_value"], "events": []},
                "dependencies": [],
            },
        )
        (alpha / "api").mkdir()
        (alpha / "api" / "__init__.py").write_text("def get_value():\n    return 1\n", "utf-8")
        (alpha / "entities").mkdir()
        (alpha / "entities" / "secret.py").write_text("SECRET = 42\n", "utf-8")
        (alpha / "tests").mkdir()
        (alpha / "tests" / "test_alpha.py").write_text("def test_ok(): pass\n", "utf-8")

        _write_meta(
            beta,
            {
                "name": "beta",
                "version": "1.0.0",
                "deployment": {"mode": "embedded"},
                "exports": {"commands": ["run"], "queries": [], "events": []},
                "dependencies": ["alpha"],
            },
        )
        (beta / "api").mkdir()
        (beta / "api" / "__init__.py").write_text(
            "from virtual_keyboard.alpha.api import get_value\n"
            "from virtual_keyboard.alpha import api as alpha_api\n"
            "from ..alpha.api import get_value as gv2\n",
            "utf-8",
        )
        (beta / "tests").mkdir()
        (beta / "tests" / "test_beta.py").write_text("def test_ok(): pass\n", "utf-8")

        report_ok = validate_project(root)
        assert report_ok.ok, f"Expected valid fixture to pass:\n{format_report(report_ok)}"
        assert report_ok.warn_count == 0, f"Unexpected warnings:\n{format_report(report_ok)}"

        # Case 2: cross-domain internal imports (absolute + relative + adapter)
        (beta / "bad.py").write_text(
            "from virtual_keyboard.alpha.entities import secret\n"
            "from ..alpha.entities import secret as rel_secret\n",
            "utf-8",
        )
        cli = pkg / "cli.py"
        cli.write_text("from virtual_keyboard.alpha.entities.secret import SECRET\n", "utf-8")
        report_bad = validate_project(root)
        assert len(report_bad.violations) == 3, (
            f"Expected 3 boundary violations:\n{format_report(report_bad)}"
        )
        (beta / "bad.py").unlink()
        cli.unlink()

        # Case 3: missing api/ and unresolved dependency
        gamma = pkg / "gamma"
        _write_meta(
            gamma,
            {
                "name": "gamma",
                "version": "0.1.0",
                "deployment": {"mode": "local"},
                "exports": {"commands": [], "queries": [], "events": []},
                "dependencies": ["nonexistent"],
            },
        )
        report_shape = validate_project(root)
        assert report_shape.error_count == 2, (
            f"Expected 2 errors (missing api/ + unresolved dep):\n{format_report(report_shape)}"
        )

    print("self-test PASS: all 3 architecture validator checks succeeded")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--path",
        type=Path,
        default=Path.cwd(),
        help="Project root directory to validate (default: current working directory).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit tests for metadata, shape, and import-boundary checks.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    report = validate_project(args.path)
    print(format_report(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
