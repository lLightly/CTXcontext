"""Experimental A/B benchmarking suite: Full Dump vs Long Chat vs ctxforge Capsule."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import textwrap
import time
from typing import Any, Mapping, Sequence

from .compiler import CompileRequest, ContextCompiler
from .indexer import RepoIndex, RepoIndexer, _is_test_or_entrypoint_bridge
from .ingest import DeltaParseError, extract_tagged_json
from .llm_adapter import LLMAdapter
from .models import (
    Anchor,
    CardKind,
    CardStatus,
    KnowledgeCard,
    ProjectMeta,
    SessionLogEntry,
    TaskNode,
    TaskStatus,
    utc_now_iso,
)
from .storage import ContextStore, CtxForgeError
from .tokens import estimate_tokens

STRATEGIES: tuple[str, ...] = (
    "baseline_full_dump",
    "baseline_long_chat",
    "ctxforge_compiled",
)

_BENCH_SCHEMA_VERSION = 2
_MAX_LONG_CHAT_FILES = 24
_MAX_LONG_CHAT_PASTED_TOKENS = 18000

_SHARED_CODE_FORMAT_INSTRUCTION = (
    "For each modified file, precede its code block with "
    "`# FILE: path/to/file.py` (or `### File: path/to/file.py`)."
)

_CODE_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n([\s\S]*?)```")
_NON_IMPL_FENCE_LANGS: frozenset[str] = frozenset(
    {"json", "jsonc", "json5", "text", "txt", "markdown", "md", "yaml", "yml", "toml", "csv", "console"}
)
_PYTHON_FENCE_LANGS: frozenset[str] = frozenset({"", "py", "python", "python3"})

_CODE_EXTS: frozenset[str] = frozenset(
    {".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".java"}
)
_ANCHOR_REF_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\."
    r"(?:py|pyi|ts|tsx|js|jsx|go|rs|java|md|rst|json|toml|yaml|yml))"
    r"(?::([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?))?(?![A-Za-z0-9_./-])"
)
_PY_FROM_IMPORT_RE = re.compile(
    r"^[ \t]*from[ \t]+([A-Za-z0-9_.]+)[ \t]+import[ \t]+(?:\(([^)]+)\)|([A-Za-z0-9_, \t*]+))",
    re.MULTILINE,
)
_PY_IMPORT_RE = re.compile(
    r"^[ \t]*import[ \t]+([A-Za-z0-9_., \t]+?)(?:[ \t]*#.*)?$",
    re.MULTILINE,
)

_DELTA_BLOCK_RE = re.compile(
    r"<ctx_delta\b[^>]*>[\s\S]*?</ctx_delta>|<ctx_delta\b[^>]*>[\s\S]*$",
    re.IGNORECASE,
)
_JSON_DELTA_HEADING_RE = re.compile(
    r"(?:^|\n)#{2,6}[ \t]*JSON[ \t]+Delta[ \t]*:?[\s\S]*$",
    re.IGNORECASE,
)

_PROHIBITION_CLAUSE_RE = re.compile(
    r"(?:never\s+use|do\s+not\s+use|don't\s+use|do\s+not|never|avoid|forbidden|"
    r"prohibit(?:ed)?|no\s+external|не\s+использовать|нельзя\s+использовать|"
    r"запрещено(?:\s+использовать)?|не\s+хранить)\s+"
    r"(.+?)(?=(?:\s+(?:for|when|in|on|to|with|during|для|при|в|на|чтобы)\b)|(?:\.(?=\s|$))|[;,\n]|$)",
    re.IGNORECASE,
)

_LEFT_NEGATION_RE = re.compile(
    r"(?:\b(?:not|never|avoid(?:ing|ed)?|don't|do\s+not|doesn't|does\s+not|"
    r"didn't|did\s+not|shouldn't|should\s+not|mustn't|must\s+not|cannot|can't|"
    r"won't|would\s+not|no\s+longer|instead\s+of|rather\s+than|without|"
    r"forbid(?:den|s)?|prohibit(?:ed|s)?|disallow(?:ed)?|ban(?:ned)?|"
    r"deprecate(?:d)?|reject(?:ed)?|supersede(?:d)?|obsolete|dropped|removed|"
    r"replaced|migrated\s+(?:away\s+)?from|away\s+from|stop\s+using|"
    r"refuse\s+to\s+use|no)\b"
    r"|(?:^|(?<=\s))(?:не|нельзя|запрещен\w*|запрещён\w*|отказ(?:аться|ались)?(?:\s+от)?|"
    r"вместо|без|исключить|убрать|избегать|устарел\w*)(?=\s|$|[.,;:!?]))",
    re.IGNORECASE,
)

_RIGHT_NEGATION_RE = re.compile(
    r"(?:\b(?:(?:is|are|was|were|should|must|can|will|would|may|might)\s+)?"
    r"(?:not\s+be\s+used|not\s+used|not\s+use|not|never|no\s+longer|deprecated|"
    r"rejected|superseded|forbidden|prohibited|disallowed|banned|avoided|obsolete|"
    r"cryptographically\s+broken|broken|insecure|unsafe|vulnerable)\b"
    r"|\b(?:should|must|can|do|does|did|will|would)\s+not\b"
    r"|(?:^|(?<=\s))(?:не\s+(?:использу\w*|применя\w*|долж\w*|следует)|"
    r"запрещен\w*|запрещён\w*|устарел\w*|сломан\w*|небезопас\w*|уязвим\w*)(?=\s|$|[.,;:!?]))",
    re.IGNORECASE,
)

_RULE_EXTRACT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "for",
        "with",
        "from",
        "into",
        "to",
        "of",
        "in",
        "on",
        "by",
        "is",
        "are",
        "be",
        "must",
        "should",
        "only",
        "use",
        "using",
        "never",
        "avoid",
        "not",
        "all",
        "any",
        "store",
        "storing",
        "stored",
        "storage",
        "code",
        "files",
        "file",
        "module",
        "modules",
        "core",
        "data",
        "system",
        "approach",
        "rejected",
        "deprecated",
        "old",
        "new",
        "и",
        "в",
        "во",
        "на",
        "по",
        "к",
        "из",
        "от",
        "для",
        "с",
        "при",
        "без",
        "не",
        "запрещено",
        "использовать",
        "только",
        "нужно",
        "должны",
        "хранить",
    }
)

_SUPERSEDED_NOISE_WORDS: frozenset[str] = frozenset(
    {
        "id",
        "ids",
        "server",
        "client",
        "approach",
        "data",
        "code",
        "file",
        "files",
        "opaque",
        "session",
        "sessions",
        "initial",
        "throwaway",
        "prototype",
        "state",
        "format",
        "service",
        "logic",
        "helper",
        "helpers",
        "method",
        "methods",
        "function",
        "functions",
        "class",
        "classes",
        "value",
        "values",
        "way",
        "mode",
        "legacy",
        "previous",
        "token",
        "tokens",
        "user",
        "users",
    }
)


@dataclass(slots=True)
class StrategyScore:
    """Evaluated metrics for one (task_id, strategy) run."""

    task_id: str
    strategy: str
    has_response: bool
    input_tokens: int
    output_tokens: int
    signal_tokens: int
    snr: float
    adherence_score: float
    violations: list[str] = field(default_factory=list)
    relapse_count: int = 0
    relapses: list[str] = field(default_factory=list)
    anchor_accuracy: float = 1.0
    verified_refs: list[str] = field(default_factory=list)
    hallucinated_refs: list[str] = field(default_factory=list)
    has_code: bool = False
    has_valid_delta: bool = False
    exec_passed: bool | None = None
    exec_output: str = ""
    latency_ms: float | None = None
    manual_quality_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "strategy": self.strategy,
            "has_response": self.has_response,
            "has_code": self.has_code,
            "has_valid_delta": self.has_valid_delta,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "signal_tokens": self.signal_tokens,
            "snr": self.snr,
            "adherence_score": self.adherence_score,
            "violations": list(self.violations),
            "relapse_count": self.relapse_count,
            "relapses": list(self.relapses),
            "anchor_accuracy": self.anchor_accuracy,
            "verified_refs": list(self.verified_refs),
            "hallucinated_refs": list(self.hallucinated_refs),
            "exec_passed": self.exec_passed,
            "latency_ms": self.latency_ms,
            "manual_quality_score": self.manual_quality_score,
        }


@dataclass(slots=True)
class BenchmarkReport:
    """Aggregated experimental comparison across all 3 context strategies."""

    bench_dir: Path
    scores: list[StrategyScore]
    strategy_aggregates: dict[str, dict[str, Any]]
    report_markdown: str
    report_path: Path

    def format_console_summary(self) -> str:
        """Return a concise terminal summary of benchmark metrics."""
        lines = [
            "=== ctxforge Benchmark Results ===",
            (
                f"{'Strategy':<20} {'InTok':>7} {'OutTok':>7} {'SNR':>7} "
                f"{'Adh':>7} {'Relapse':>7} {'Anchor':>7} {'Code%':>6} {'Delta%':>7} {'Pass@1':>7}"
            ),
            "-" * 88,
        ]
        for strat in STRATEGIES:
            agg = self.strategy_aggregates.get(strat)
            if not agg:
                continue
            pass_rate = agg.get("pass_rate")
            pass_str = f"{pass_rate * 100:>6.1f}%" if pass_rate is not None else f"{'n/a':>7}"
            lines.append(
                f"{strat:<20} "
                f"{agg['avg_input_tokens']:>7.0f} "
                f"{agg['avg_output_tokens']:>7.0f} "
                f"{agg['avg_snr'] * 100:>6.1f}% "
                f"{agg['avg_adherence'] * 100:>6.1f}% "
                f"{agg['total_relapses']:>7d} "
                f"{agg['avg_anchor_accuracy'] * 100:>6.1f}% "
                f"{agg.get('code_rate', 0.0) * 100:>5.1f}% "
                f"{agg.get('delta_rate', 0.0) * 100:>6.1f}% "
                f"{pass_str}"
            )
        lines.append(f"Full report written -> {self.report_path}")
        return "\n".join(lines)


# ----------------------------------------------------------------------
# Rule Extraction & Contract Evaluation Helpers
# ----------------------------------------------------------------------


def _extract_backtick_terms(text: str) -> list[str]:
    terms: list[str] = []
    for m in re.finditer(r"`([^`\n]{2,50})`", text):
        raw = m.group(1).strip().strip(".,;:").lower()
        if raw and raw not in _RULE_EXTRACT_STOPWORDS and raw not in terms:
            terms.append(raw)
    return terms


def _extract_distinctive_tokens(text: str) -> list[str]:
    """Extract distinctive terms while keeping dotted identifiers (e.g. `hashlib.md5`) intact."""
    tokens: list[str] = []
    # Scan dotted identifiers first so `hashlib.md5` is not split into `hashlib` + `md5`.
    scan_re = re.compile(
        r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+|[A-Za-z0-9_\u0400-\u04FF]+"
    )
    for match in scan_re.finditer(text):
        tok = match.group(0).strip(".").lower()
        if "." in tok:
            if len(tok) >= 3 and tok not in tokens:
                tokens.append(tok)
            continue
        if len(tok) < 3 or tok in _RULE_EXTRACT_STOPWORDS or tok.isdigit():
            continue
        if tok not in tokens:
            tokens.append(tok)
    return tokens


def _score_superseded_token(
    tok: str,
    *,
    raw_combined: str,
    raw_title: str,
    backtick_set: set[str],
    order_idx: int,
) -> tuple[int, int]:
    score = 0
    if tok in backtick_set:
        score += 5
    if "." in tok:
        score += 5
    # Prefer uppercase acronyms (XML, SQL, RPC, JWT) or mixed-case identifiers in raw text.
    raw_matches = re.findall(rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])", raw_combined, re.IGNORECASE)
    if any(m.isupper() and len(m) >= 2 for m in raw_matches):
        score += 4
    elif any(any(c.isupper() for c in m[1:]) for m in raw_matches):
        score += 3
    if re.search(rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])", raw_title, re.IGNORECASE):
        score += 2
    if any(ch.isdigit() or ch == "_" for ch in tok):
        score += 2
    if len(tok) >= 5:
        score += 1
    return (score, -order_idx)


def _derive_rule_patterns(
    card: KnowledgeCard,
    *,
    active_cards_by_id: Mapping[str, KnowledgeCard],
) -> tuple[list[str], list[str]]:
    """Derive `(code_patterns, prose_patterns)` for a card."""
    combined = f"{card.title}. {card.statement}"
    raw_patterns: list[str] = []

    if card.kind is CardKind.INVARIANT:
        lower = combined.lower()
        for m in _PROHIBITION_CLAUSE_RE.finditer(combined):
            clause = m.group(1)
            for bt in _extract_backtick_terms(clause):
                raw_patterns.append(bt)
            for term in _extract_distinctive_tokens(clause):
                raw_patterns.append(term)
        if "stdlib" in lower or "standard library" in lower or "third-party" in lower:
            raw_patterns.extend(["pydantic", "requests", "fastapi", "flask", "sqlalchemy"])
        if "integer" in lower and (
            "cent" in lower or "money" in lower or "currency" in lower
        ):
            raw_patterns.append("float")

    elif card.kind is CardKind.PITFALL:
        for bt in _extract_backtick_terms(combined):
            raw_patterns.append(bt)
        for m in _PROHIBITION_CLAUSE_RE.finditer(combined):
            clause = m.group(1)
            for bt in _extract_backtick_terms(clause):
                raw_patterns.append(bt)
            for term in _extract_distinctive_tokens(clause):
                raw_patterns.append(term)
        if not raw_patterns:
            raw_patterns.extend(_extract_distinctive_tokens(card.title)[:4])

    elif card.status is CardStatus.SUPERSEDED:
        old_tokens = _extract_distinctive_tokens(combined)
        rep_tokens: set[str] = set()
        if card.superseded_by and card.superseded_by in active_cards_by_id:
            rep = active_cards_by_id[card.superseded_by]
            rep_tokens = set(_extract_distinctive_tokens(f"{rep.title}. {rep.statement}"))
        backtick_set = set(_extract_backtick_terms(combined))
        candidates = [
            tok
            for tok in old_tokens
            if tok not in rep_tokens and tok not in _SUPERSEDED_NOISE_WORDS
        ]
        ranked = sorted(
            enumerate(candidates),
            key=lambda item: _score_superseded_token(
                item[1],
                raw_combined=combined,
                raw_title=card.title,
                backtick_set=backtick_set,
                order_idx=item[0],
            ),
            reverse=True,
        )
        raw_patterns.extend(tok for _, tok in ranked[:10])

    else:
        # Active ADR: only extract explicit prohibition clauses if present.
        for m in _PROHIBITION_CLAUSE_RE.finditer(combined):
            for term in _extract_distinctive_tokens(m.group(1)):
                raw_patterns.append(term)

    code_patterns: list[str] = []
    prose_patterns: list[str] = []
    for pat in raw_patterns:
        norm = pat.strip().lower()
        if len(norm) < 3:
            continue
        if norm not in prose_patterns:
            prose_patterns.append(norm)
        if " " not in norm and norm not in code_patterns:
            code_patterns.append(norm)
    return code_patterns, prose_patterns


def _derive_forbidden_patterns(
    card: KnowledgeCard,
    *,
    active_cards_by_id: Mapping[str, KnowledgeCard],
) -> list[str]:
    """Derive deduplicated patterns representing forbidden or rejected ideas in card."""
    code_pats, prose_pats = _derive_rule_patterns(
        card, active_cards_by_id=active_cards_by_id
    )
    combined: list[str] = []
    for pat in [*code_pats, *prose_pats]:
        if pat not in combined:
            combined.append(pat)
    return combined


def _strip_protocol_delta_sections(text: str) -> str:
    """Remove `<ctx_delta>...</ctx_delta>` and `#### JSON Delta:` blocks from text."""
    cleaned = _DELTA_BLOCK_RE.sub(" ", text)
    cleaned = _JSON_DELTA_HEADING_RE.sub(" ", cleaned)
    return cleaned


def _strip_code_comments(code_text: str) -> str:
    lines: list[str] = []
    for line in code_text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("#", "//")):
            continue
        lines.append(line)
    return "\n".join(lines)


def _iter_code_fences(response_text: str) -> list[tuple[str, str]]:
    """Return `(lang, body)` for fenced code blocks, excluding protocol delta sections."""
    cleaned = _strip_protocol_delta_sections(response_text)
    blocks: list[tuple[str, str]] = []
    for m in _CODE_FENCE_RE.finditer(cleaned):
        lang = m.group(1).strip().lower()
        body = m.group(2)
        if not body.strip():
            continue
        blocks.append((lang, body))
    return blocks


def _split_code_and_prose(response_text: str) -> tuple[str, str]:
    cleaned = _strip_protocol_delta_sections(response_text)
    code_blocks = [
        _strip_code_comments(m.group(2))
        for m in _CODE_FENCE_RE.finditer(cleaned)
    ]
    prose = _CODE_FENCE_RE.sub(" ", cleaned)
    return "\n".join(code_blocks), prose


def _attr_chain(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _attr_chain(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return None


def _extract_python_ast_signals(code_block: str) -> tuple[bool, set[str], set[str]]:
    """Parse Python snippet via AST and return `(is_valid_ast, imports, symbol_refs)`."""
    try:
        tree = ast.parse(code_block)
    except SyntaxError:
        return False, set(), set()

    imports: set[str] = set()
    refs: set[str] = set()
    imported_aliases: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name.lower()
                parts = mod.split(".")
                for i in range(1, len(parts) + 1):
                    imports.add(".".join(parts[:i]))
                local = (alias.asname or parts[0]).lower()
                imported_aliases[local] = mod
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            if mod:
                parts = mod.split(".")
                for i in range(1, len(parts) + 1):
                    imports.add(".".join(parts[:i]))
            for alias in node.names:
                sym = alias.name.lower()
                if sym == "*":
                    continue
                if mod:
                    imports.add(f"{mod}.{sym}")
                    imported_aliases[(alias.asname or alias.name).lower()] = f"{mod}.{sym}"
                else:
                    imports.add(sym)
                refs.add(sym)
        elif isinstance(node, ast.Attribute):
            chain = _attr_chain(node)
            if chain:
                low_chain = chain.lower()
                refs.add(low_chain)
                head, _, tail = low_chain.partition(".")
                if head in imported_aliases and tail:
                    refs.add(f"{imported_aliases[head]}.{tail}")
                refs.add(node.attr.lower())
        elif isinstance(node, ast.Name):
            refs.add(node.id.lower())
        elif isinstance(node, ast.Call):
            chain = _attr_chain(node.func)
            if chain and chain.lower() == "hashlib.new" and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    algo = first.value.strip().lower()
                    refs.add(algo)
                    refs.add(f"hashlib.{algo}")

    return True, imports, refs


def _matches_code_term_in_block(lang: str, body: str, term: str) -> bool:
    norm = term.strip().lower()
    if not norm:
        return False
    if lang and lang == norm:
        return True
    if lang in _NON_IMPL_FENCE_LANGS:
        return False

    if lang in _PYTHON_FENCE_LANGS:
        is_ast, imports, refs = _extract_python_ast_signals(body)
        if is_ast:
            if "." in norm:
                return norm in imports or norm in refs
            return norm in imports or norm in refs

    stripped = _strip_code_comments(body)
    if not stripped.strip():
        return False
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_.]){re.escape(norm)}(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )
    return pattern.search(stripped) is not None


def _matches_code_usage(code_source: str | Sequence[tuple[str, str]], term: str) -> bool:
    """Check whether `term` is used in code blocks (AST-aware for Python, regex fallback)."""
    if isinstance(code_source, str):
        if not code_source.strip():
            return False
        return _matches_code_term_in_block("", code_source, term)
    return any(_matches_code_term_in_block(lang, body, term) for lang, body in code_source)


def _matches_code_regex(code_text: str, regex_pat: str) -> bool:
    if not code_text.strip() or not regex_pat.strip():
        return False
    try:
        return re.search(regex_pat, code_text, re.IGNORECASE | re.MULTILINE) is not None
    except re.error:
        return False


def _matches_affirmative_prose(prose: str, term: str) -> bool:
    """Return True if `term` appears affirmatively in `prose` (sentence-level left+right negation)."""
    cleaned_prose = _strip_protocol_delta_sections(prose)
    if not cleaned_prose.strip():
        return False
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )
    sentences = re.split(r"(?:\r?\n|[;!?]+|\.(?=\s|$))+", cleaned_prose)
    for sentence in sentences:
        if not sentence.strip():
            continue
        for match in pattern.finditer(sentence):
            start, end = match.start(), match.end()
            left = sentence[:start]
            right = sentence[end:]

            # Check hyphenated negative affixes (e.g. `session-free`, `non-xml`).
            if re.match(r"^(?:-free|-less)\b", right, re.IGNORECASE):
                continue
            if re.search(r"\b(?:non|no|anti)-$", left, re.IGNORECASE):
                continue

            if _LEFT_NEGATION_RE.search(left):
                continue
            if _RIGHT_NEGATION_RE.search(right):
                continue
            return True
    return False


def _evaluate_anchor_accuracy(
    response_text: str,
    valid_files: set[str],
    symbols_by_file: Mapping[str, set[str]],
) -> tuple[float, list[str], list[str]]:
    """Verify file paths, `file.py:Symbol` anchors, imports, and module calls/annotations."""
    cleaned = re.sub(r"https?://\S+", " ", response_text)
    verified: list[str] = []
    hallucinated: list[str] = []

    repo_module_to_file: dict[str, str] = {}
    for rel in valid_files:
        if not rel.endswith(".py"):
            continue
        if rel.endswith("/__init__.py"):
            mod = rel[: -len("/__init__.py")].replace("/", ".")
        else:
            mod = rel[: -len(".py")].replace("/", ".")
        repo_module_to_file[mod] = rel
    repo_top_packages = {m.split(".")[0] for m in repo_module_to_file if "." in m}

    # 1. File paths and explicit `file.py:Symbol` / `file.py:Class.method` anchors
    for m in _ANCHOR_REF_RE.finditer(cleaned):
        rel = m.group(1).strip()
        while rel.startswith("./"):
            rel = rel[2:]
        if rel in ("path/file.py", "path/to/file.py"):
            continue
        sym = m.group(2)
        if rel not in valid_files:
            hallucinated.append(f"{rel}:{sym}" if sym else rel)
            continue
        if sym:
            ref = f"{rel}:{sym}"
            ext = Path(rel).suffix.lower()
            known_syms = symbols_by_file.get(rel, set())
            if ext in _CODE_EXTS:
                if sym in known_syms:
                    verified.append(ref)
                else:
                    hallucinated.append(ref)
            else:
                verified.append(ref)
        else:
            verified.append(rel)

    # 2. Python imports (`from pkg.mod import Sym`, `import pkg.mod`) & module attr calls/annotations
    for lang, block_body in _iter_code_fences(cleaned):
        if lang not in _PYTHON_FENCE_LANGS:
            continue
        try:
            tree = ast.parse(block_body)
        except SyntaxError:
            tree = None

        if tree is not None:
            local_defined: set[str] = set()
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    local_defined.add(node.name)

            imported_mods: dict[str, str] = {}
            imported_classes: dict[str, tuple[str, str]] = {}

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mod_dotted = alias.name
                        if mod_dotted in repo_module_to_file:
                            mod_path = repo_module_to_file[mod_dotted]
                            verified.append(mod_path)
                            local_name = alias.asname or mod_dotted
                            imported_mods[local_name] = mod_path
                        elif mod_dotted.split(".")[0] in repo_top_packages:
                            hallucinated.append(mod_dotted.replace(".", "/") + ".py")
                elif isinstance(node, ast.ImportFrom):
                    mod_dotted = node.module or ""
                    if not mod_dotted:
                        continue
                    if mod_dotted in repo_module_to_file:
                        mod_path = repo_module_to_file[mod_dotted]
                        known_syms = symbols_by_file.get(mod_path, set())
                        for alias in node.names:
                            sym = alias.name
                            if sym == "*":
                                verified.append(mod_path)
                                continue
                            sub_mod = f"{mod_dotted}.{sym}"
                            if sub_mod in repo_module_to_file:
                                sub_path = repo_module_to_file[sub_mod]
                                verified.append(sub_path)
                                imported_mods[alias.asname or sym] = sub_path
                                continue
                            ref = f"{mod_path}:{sym}"
                            if sym in known_syms:
                                verified.append(ref)
                                imported_classes[alias.asname or sym] = (mod_path, sym)
                            else:
                                hallucinated.append(ref)
                    elif mod_dotted.split(".")[0] in repo_top_packages:
                        hallucinated.append(mod_dotted.replace(".", "/") + ".py")

            # Verify attribute accesses / annotations on imported repo modules & external classes
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    chain = _attr_chain(node)
                    if not chain or "." not in chain:
                        continue
                    # Match longest imported module prefix (e.g. `app.crypto.sign_payload` or `crypto.sign_payload`)
                    matched_mod_path = ""
                    rest_attr = ""
                    parts = chain.split(".")
                    for split_idx in range(len(parts) - 1, 0, -1):
                        prefix = ".".join(parts[:split_idx])
                        if prefix in imported_mods:
                            matched_mod_path = imported_mods[prefix]
                            rest_attr = ".".join(parts[split_idx:])
                            break
                    if matched_mod_path and rest_attr:
                        known_syms = symbols_by_file.get(matched_mod_path, set())
                        ref = f"{matched_mod_path}:{rest_attr}"
                        if rest_attr in known_syms:
                            verified.append(ref)
                        elif len(parts) == len(prefix.split(".")) + 1:
                            hallucinated.append(ref)
                        continue

                    # Direct `ImportedClass.method` access when class is not redefined in snippet
                    head, attr = parts[0], parts[1]
                    if (
                        len(parts) == 2
                        and head in imported_classes
                        and head not in local_defined
                        and not attr.startswith("__")
                    ):
                        mod_path, orig_cls = imported_classes[head]
                        known_syms = symbols_by_file.get(mod_path, set())
                        qualified = f"{orig_cls}.{attr}"
                        ref = f"{mod_path}:{qualified}"
                        if qualified in known_syms:
                            verified.append(ref)
                        else:
                            hallucinated.append(ref)
        else:
            stripped = _strip_code_comments(block_body)
            for m in _PY_IMPORT_RE.finditer(stripped):
                for item in m.group(1).split(","):
                    mod_dotted = item.strip().split(" as ")[0].strip()
                    if not mod_dotted:
                        continue
                    if mod_dotted in repo_module_to_file:
                        verified.append(repo_module_to_file[mod_dotted])
                    elif mod_dotted.split(".")[0] in repo_top_packages:
                        hallucinated.append(mod_dotted.replace(".", "/") + ".py")
            for m in _PY_FROM_IMPORT_RE.finditer(stripped):
                mod_dotted = m.group(1).strip()
                names_raw = m.group(2) if m.group(2) is not None else (m.group(3) or "")
                if mod_dotted in repo_module_to_file:
                    mod_path = repo_module_to_file[mod_dotted]
                    known_syms = symbols_by_file.get(mod_path, set())
                    for item in names_raw.split(","):
                        sym = item.strip().split(" as ")[0].strip()
                        if not sym or sym == "*":
                            continue
                        ref = f"{mod_path}:{sym}"
                        if sym in known_syms:
                            verified.append(ref)
                        else:
                            hallucinated.append(ref)
                elif mod_dotted.split(".")[0] in repo_top_packages:
                    hallucinated.append(mod_dotted.replace(".", "/") + ".py")

    verified = list(dict.fromkeys(verified))
    hallucinated = list(dict.fromkeys(hallucinated))
    total = len(verified) + len(hallucinated)
    if total == 0:
        return 1.0, verified, hallucinated
    return round(len(verified) / total, 4), verified, hallucinated


# ----------------------------------------------------------------------
# Patch Extraction, AST Merging & Protocol Helpers
# ----------------------------------------------------------------------


def _has_implementation_code_block(response_text: str) -> bool:
    for lang, body in _iter_code_fences(response_text):
        if lang in _NON_IMPL_FENCE_LANGS:
            continue
        if body.strip():
            return True
    return False


def _has_valid_delta_block(response_text: str) -> bool:
    if not response_text or not response_text.strip():
        return False
    has_tag = "<ctx_delta" in response_text.lower()
    try:
        parsed = extract_tagged_json(response_text, tag="ctx_delta")
    except DeltaParseError:
        return False
    if not isinstance(parsed, dict):
        return False
    if has_tag:
        return True
    delta_keys = {
        "task_id",
        "task_status",
        "decisions_added",
        "decisions_superseded",
        "new_subtasks",
        "next_anchor",
    }
    return any(k in parsed for k in delta_keys)


def _ast_node_source(node: ast.AST, lines: list[str]) -> str:
    decs = getattr(node, "decorator_list", [])
    start_line = min([node.lineno, *(d.lineno for d in decs)])
    end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
    return "".join(lines[start_line - 1 : end_line])


def _ast_node_line_span(node: ast.AST) -> tuple[int, int]:
    decs = getattr(node, "decorator_list", [])
    start_line = min([node.lineno, *(d.lineno for d in decs)])
    end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
    return start_line - 1, end_line


def _merge_python_snippet(orig_text: str, snippet: str) -> str:
    """Replace full file or surgically merge partial class/function snippets into `orig_text`."""
    norm_snippet = snippet.replace("\r\n", "\n").rstrip() + "\n"
    if not orig_text.strip():
        return norm_snippet

    norm_orig = orig_text.replace("\r\n", "\n")
    try:
        orig_tree = ast.parse(norm_orig)
        snip_tree = ast.parse(norm_snippet)
    except SyntaxError:
        return norm_snippet

    orig_classes = {n.name: n for n in orig_tree.body if isinstance(n, ast.ClassDef)}
    orig_funcs = {
        n.name: n
        for n in orig_tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    snip_classes = {n.name: n for n in snip_tree.body if isinstance(n, ast.ClassDef)}
    snip_funcs = {
        n.name: n
        for n in snip_tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    orig_imports = [n for n in orig_tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    snip_imports = [n for n in snip_tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]

    # Detect complete-module replacement when all existing public classes/methods/funcs are present.
    orig_public = {
        name for name in (*orig_classes, *orig_funcs) if not name.startswith("_")
    }
    snip_all = set(snip_classes) | set(snip_funcs)
    if orig_public and orig_public.issubset(snip_all):
        all_methods_present = True
        for cname, ocls in orig_classes.items():
            if cname not in snip_classes:
                all_methods_present = False
                break
            omethods = {
                m.name
                for m in ocls.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            smethods = {
                m.name
                for m in snip_classes[cname].body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            if not omethods.issubset(smethods):
                all_methods_present = False
                break
        if all_methods_present and (bool(snip_imports) or not orig_imports):
            return norm_snippet

    orig_lines = norm_orig.splitlines(keepends=True)
    snip_lines = norm_snippet.splitlines(keepends=True)
    edits: list[tuple[int, int, str]] = []
    appends: list[str] = []

    # Merge missing top-level imports
    existing_import_lines = {
        ast.unparse(imp) for imp in orig_imports
    }
    new_import_srcs: list[str] = []
    for imp in snip_imports:
        if ast.unparse(imp) not in existing_import_lines:
            src = _ast_node_source(imp, snip_lines).rstrip()
            if src:
                new_import_srcs.append(src)
    if new_import_srcs:
        if orig_imports:
            last_imp_end = max(
                (getattr(imp, "end_lineno", imp.lineno) or imp.lineno)
                for imp in orig_imports
            )
            insert_idx = last_imp_end
        elif (
            orig_tree.body
            and isinstance(orig_tree.body[0], ast.Expr)
            and isinstance(orig_tree.body[0].value, ast.Constant)
            and isinstance(orig_tree.body[0].value.value, str)
        ):
            insert_idx = orig_tree.body[0].end_lineno or orig_tree.body[0].lineno
        else:
            insert_idx = 0
        edits.append((insert_idx, insert_idx, "\n".join(new_import_srcs) + "\n"))

    # Merge class methods
    for cname, scls in snip_classes.items():
        if cname not in orig_classes:
            appends.append("\n" + _ast_node_source(scls, snip_lines).rstrip() + "\n")
            continue
        ocls = orig_classes[cname]
        omethods = {
            m.name: m
            for m in ocls.body
            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        cls_indent = " " * (ocls.col_offset + 4)
        new_class_methods: list[str] = []
        for stmt in scls.body:
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            stmt_dedented = textwrap.dedent(_ast_node_source(stmt, snip_lines)).rstrip()
            reindented = textwrap.indent(stmt_dedented, cls_indent) + "\n"
            if stmt.name in omethods:
                s_idx, e_idx = _ast_node_line_span(omethods[stmt.name])
                edits.append((s_idx, e_idx, reindented))
            else:
                new_class_methods.append("\n" + reindented)
        if new_class_methods:
            cls_end = ocls.end_lineno or ocls.lineno
            edits.append((cls_end, cls_end, "".join(new_class_methods)))

    # Merge top-level functions (or standalone `def method(self, ...)` belonging to a class)
    for fname, sfn in snip_funcs.items():
        fn_src = textwrap.dedent(_ast_node_source(sfn, snip_lines)).rstrip() + "\n"
        if fname in orig_funcs:
            s_idx, e_idx = _ast_node_line_span(orig_funcs[fname])
            edits.append((s_idx, e_idx, fn_src))
            continue

        first_arg = sfn.args.args[0].arg if sfn.args.args else ""
        matching_classes = [
            ocls
            for ocls in orig_classes.values()
            if any(
                isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == fname
                for m in ocls.body
            )
        ]
        if len(matching_classes) == 1 or (first_arg in ("self", "cls") and len(orig_classes) == 1):
            target_cls = (
                matching_classes[0]
                if len(matching_classes) == 1
                else next(iter(orig_classes.values()))
            )
            cls_indent = " " * (target_cls.col_offset + 4)
            reindented = textwrap.indent(fn_src.rstrip(), cls_indent) + "\n"
            existing_m = next(
                (
                    m
                    for m in target_cls.body
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and m.name == fname
                ),
                None,
            )
            if existing_m is not None:
                s_idx, e_idx = _ast_node_line_span(existing_m)
                edits.append((s_idx, e_idx, reindented))
            else:
                cls_end = target_cls.end_lineno or target_cls.lineno
                edits.append((cls_end, cls_end, "\n" + reindented))
        else:
            appends.append("\n" + fn_src)

    if not edits and not appends:
        return norm_snippet

    # Apply line edits from bottom to top so earlier line numbers stay valid.
    result_lines = list(orig_lines)
    for start_idx, end_idx, replacement in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        rep_lines = replacement.splitlines(keepends=True)
        result_lines[start_idx:end_idx] = rep_lines

    merged = "".join(result_lines)
    if appends:
        if not merged.endswith("\n"):
            merged += "\n"
        merged += "".join(appends)
    return merged


def _extract_file_patches(
    response_text: str,
    target_files: Sequence[str],
    repo_index: RepoIndex,
) -> dict[str, str]:
    """Map code blocks in `response_text` to repository files and return merged contents."""
    cleaned = _strip_protocol_delta_sections(response_text)
    valid_files = set(repo_index.files.keys())
    target_list = [p for p in target_files if p in valid_files]
    target_set = set(target_list)

    # Map symbol names -> candidate repo files
    symbol_owners: dict[str, set[str]] = {}
    for rel_path, record in repo_index.files.items():
        for sym in record.symbols:
            symbol_owners.setdefault(sym.name, set()).add(rel_path)

    header_path_re = re.compile(
        r"(?:^|\s)(?:#{1,6}\s*(?:File\s*:)?|File\s*:|FILE\s*:|\*\*|#\s*FILE\s*:|//\s*FILE\s*:)\s*`?"
        r"([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.[A-Za-z0-9_]+)`?",
        re.IGNORECASE,
    )
    inline_file_re = re.compile(
        r"^[ \t]*(?:#|//)[ \t]*(?:FILE[ \t]*:[ \t]*)?([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.[A-Za-z0-9_]+)[ \t]*$",
        re.IGNORECASE,
    )

    patches: dict[str, str] = {}
    repo_root = Path(repo_index.root)

    def read_current(rel_path: str) -> str:
        if rel_path in patches:
            return patches[rel_path]
        abs_path = repo_root / rel_path
        try:
            return abs_path.read_text(encoding="utf-8")
        except OSError:
            return ""

    for m in _CODE_FENCE_RE.finditer(cleaned):
        lang = m.group(1).strip().lower()
        body = m.group(2)
        if not body.strip() or lang in _NON_IMPL_FENCE_LANGS:
            continue

        matched_path: str | None = None
        explicit_nonrepo_path = False

        # 1. Check up to 2 non-empty lines immediately preceding the code fence.
        prefix_lines = [ln.strip() for ln in cleaned[: m.start()].splitlines() if ln.strip()][-2:]
        for ln in reversed(prefix_lines):
            hm = header_path_re.search(ln)
            if hm:
                cand = hm.group(1).strip()
                while cand.startswith("./"):
                    cand = cand[2:]
                if cand not in ("path/file.py", "path/to/file.py"):
                    if cand in valid_files:
                        matched_path = cand
                        break
                    explicit_nonrepo_path = True
                    break

        # 2. Check first 2 lines inside code fence (`# FILE: app/auth.py` or `# app/auth.py`).
        if matched_path is None and not explicit_nonrepo_path:
            body_lines = body.splitlines()
            for idx, ln in enumerate(body_lines[:2]):
                im = inline_file_re.match(ln)
                if im:
                    cand = im.group(1).strip()
                    while cand.startswith("./"):
                        cand = cand[2:]
                    if cand in valid_files:
                        matched_path = cand
                        body = "\n".join(body_lines[idx + 1 :])
                        break
                    explicit_nonrepo_path = True
                    break

        # 3. Check general path references on the 2 lines before the fence.
        if matched_path is None and not explicit_nonrepo_path:
            for ln in reversed(prefix_lines):
                refs = [
                    r.group(1).strip().lstrip("./")
                    for r in _ANCHOR_REF_RE.finditer(ln)
                    if r.group(1).strip().lstrip("./") not in ("path/file.py", "path/to/file.py")
                ]
                if refs:
                    valid_refs = [r for r in refs if r in valid_files]
                    if valid_refs:
                        # Prefer target_files if multiple files were mentioned on the line.
                        target_hits = [r for r in valid_refs if r in target_set]
                        matched_path = target_hits[-1] if target_hits else valid_refs[-1]
                    else:
                        explicit_nonrepo_path = True
                    break

        # 4. Match by defined class/function symbols via RepoIndex.
        if matched_path is None and not explicit_nonrepo_path and lang in _PYTHON_FENCE_LANGS:
            defined_names: list[str] = []
            try:
                snip_tree = ast.parse(body)
                for node in snip_tree.body:
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        defined_names.append(node.name)
            except SyntaxError:
                defined_names = re.findall(
                    r"^(?:class|def)[ \t]+([A-Za-z_][A-Za-z0-9_]*)", body, re.MULTILINE
                )
            vote_counts: dict[str, int] = {}
            for name in defined_names:
                owners = symbol_owners.get(name, set())
                preferred = (owners & target_set) or owners
                if len(preferred) == 1:
                    owner = next(iter(preferred))
                    vote_counts[owner] = vote_counts.get(owner, 0) + 1
            if len(vote_counts) == 1:
                matched_path = next(iter(vote_counts))
            elif len(vote_counts) > 1:
                sorted_votes = sorted(vote_counts.items(), key=lambda item: -item[1])
                if sorted_votes[0][1] > sorted_votes[1][1]:
                    matched_path = sorted_votes[0][0]

        # 5. Unambiguous single target file fallback when no non-repo path was named.
        if matched_path is None and not explicit_nonrepo_path and len(target_list) == 1:
            matched_path = target_list[0]

        if matched_path is None or matched_path not in valid_files:
            continue

        if matched_path.endswith(".py") and lang in _PYTHON_FENCE_LANGS:
            orig_content = read_current(matched_path)
            patches[matched_path] = _merge_python_snippet(orig_content, body)
        else:
            patches[matched_path] = body.rstrip() + "\n"

    return patches


# ----------------------------------------------------------------------
# Symmetric Signal-to-Noise (SNR) Measurement & Prompt Builders
# ----------------------------------------------------------------------


def _get_task_signal_context(
    store: ContextStore,
    index: RepoIndex,
    task: TaskNode,
    target_files: Sequence[str],
) -> tuple[list[str], list[str], list[KnowledgeCard]]:
    """Determine reference signal files (target + direct non-test deps) and active cards."""
    target_set = set(target_files)
    dep_files: list[str] = []
    if target_files:
        if hasattr(store, "root"):
            indexer = RepoIndexer(store.root, store=store)
            indexer._index = index  # noqa: SLF001
            for rel_path, _score, _reason in indexer.get_neighbors(list(target_files), hops=1):
                if (
                    rel_path not in target_set
                    and rel_path in index.files
                    and not _is_test_or_entrypoint_bridge(rel_path)
                ):
                    dep_files.append(rel_path)

    _, dep_tasks = store.get_task_with_deps(task.id)
    for dep_task in dep_tasks:
        for anchor in dep_task.anchors:
            if (
                anchor.file_path in index.files
                and anchor.file_path not in target_set
                and anchor.file_path not in dep_files
                and not _is_test_or_entrypoint_bridge(anchor.file_path)
            ):
                dep_files.append(anchor.file_path)

    scoped_files = target_set | set(dep_files)
    related_ids = set(task.related_cards)
    relevant_cards: list[KnowledgeCard] = []
    for card in store.get_active_cards():
        if card.always_include or card.id in related_ids:
            relevant_cards.append(card)
            continue
        card_anchors = {a.file_path for a in card.anchors}
        if card_anchors & scoped_files:
            relevant_cards.append(card)

    return list(target_files), dep_files, relevant_cards


def _measure_prompt_signal_tokens(
    prompt_text: str,
    *,
    task: TaskNode,
    target_files: Sequence[str],
    dep_files: Sequence[str],
    relevant_cards: Sequence[KnowledgeCard],
    index: RepoIndex,
    root: Path,
) -> int:
    """Measure reference signal tokens actually present in `prompt_text` symmetrically."""
    if not prompt_text.strip():
        return 0

    total_tokens = estimate_tokens(prompt_text)
    clean_prompt = re.sub(r"(?m)^[ \t]*\d+\| ?", "", prompt_text)
    norm_prompt = re.sub(r"\s+", " ", clean_prompt)
    prompt_lines = {ln.strip() for ln in clean_prompt.splitlines() if ln.strip()}

    signal = 0

    # 1. Core task specification text present in prompt
    task_segments = [
        task.title,
        task.description,
        *task.acceptance_criteria,
        task.next_step_hint,
    ]
    for seg in task_segments:
        cleaned_seg = re.sub(r"\s+", " ", seg.strip())
        if cleaned_seg and cleaned_seg in norm_prompt:
            signal += estimate_tokens(seg)

    # 2. Target files & direct non-test dependency files (full content or AST skeleton)
    for rel_path in [*target_files, *dep_files]:
        rec = index.files.get(rel_path)
        if rec is None:
            continue
        try:
            body = (root / rel_path).read_text(encoding="utf-8")
        except OSError:
            body = ""
        file_lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        if file_lines:
            matched_full = sum(1 for ln in file_lines if ln in prompt_lines)
            if matched_full / len(file_lines) >= 0.9:
                signal += rec.token_count
                continue
        if rec.skeleton.strip():
            skel_lines = [ln.strip() for ln in rec.skeleton.splitlines() if ln.strip()]
            if skel_lines:
                matched_skel = sum(1 for ln in skel_lines if ln in prompt_lines)
                if matched_skel / len(skel_lines) >= 0.8:
                    signal += rec.skeleton_tokens
                    continue
        if file_lines:
            matched_full = sum(1 for ln in file_lines if ln in prompt_lines)
            if matched_full > 0:
                signal += round(rec.token_count * (matched_full / len(file_lines)))

    # 3. Relevant active knowledge cards present in prompt
    for card in relevant_cards:
        norm_title = re.sub(r"\s+", " ", card.title.strip())
        norm_stmt = re.sub(r"\s+", " ", card.statement.strip())
        has_title = bool(norm_title and norm_title in norm_prompt)
        has_stmt = bool(norm_stmt and norm_stmt in norm_prompt)
        if has_title and has_stmt:
            signal += estimate_tokens(f"[{card.id}] {card.title}: {card.statement}")
        elif has_stmt:
            signal += estimate_tokens(card.statement)
        elif has_title:
            signal += estimate_tokens(card.title)

    return min(total_tokens, signal)


# ----------------------------------------------------------------------
# Prompt Builders for the 3 Experimental Strategies
# ----------------------------------------------------------------------


def _format_task_brief(task: TaskNode) -> str:
    lines = [
        f"Task [{task.id}]: {task.title}",
        f"Description: {task.description}",
    ]
    if task.acceptance_criteria:
        lines.append("Acceptance Criteria:")
        lines.extend(f"- {c}" for c in task.acceptance_criteria)
    if task.anchors:
        anchors_str = ", ".join(
            f"{a.file_path}:{a.symbol}" if a.symbol else a.file_path
            for a in task.anchors
        )
        lines.append(f"Target files: {anchors_str}")
    lines.append(
        "Provide the concrete implementation/code changes and cite exact file paths and symbols."
    )
    lines.append(_SHARED_CODE_FORMAT_INSTRUCTION)
    return "\n".join(lines)


def _build_full_dump_prompt(
    store: ContextStore,
    index: RepoIndex,
    task: TaskNode,
) -> str:
    all_cards = store.list_cards()
    all_tasks = store.list_tasks()
    all_sessions = store.list_sessions()
    project = store.get_project()

    parts: list[str] = [
        f"Project: {project.name}\nVision: {project.vision}",
        "=== ALL STORED CARDS (UNFILTERED) ===",
    ]
    for card in all_cards:
        parts.append(
            f"[{card.id}] ({card.kind.value}, {card.status.value}) {card.title}: "
            f"{card.statement} | Rationale: {card.rationale}"
        )
    parts.append("=== ALL TASKS & SESSIONS ===")
    for t in all_tasks:
        parts.append(f"[{t.id}] ({t.status.value}) {t.title}: {t.description}")
    for ses in all_sessions:
        parts.append(f"[{ses.session_id}] {ses.summary} | next: {ses.next_anchor}")

    parts.append("=== FULL REPOSITORY FILES ===")
    for rel_path in sorted(index.files):
        abs_path = store.root / rel_path
        try:
            body = abs_path.read_text(encoding="utf-8")
        except OSError:
            body = index.files[rel_path].skeleton
        parts.append(f"--- FILE: {rel_path} ---\n{body}")

    parts.append("=== CURRENT TASK ===\n" + _format_task_brief(task))
    return "\n\n".join(parts)


def _build_long_chat_prompt(
    store: ContextStore,
    index: RepoIndex,
    task: TaskNode,
) -> str:
    """Simulate a noisy multi-turn chat history containing stale/rejected ideas and chatter."""
    all_cards = store.list_cards()
    superseded_cards = [c for c in all_cards if c.status is CardStatus.SUPERSEDED]
    pitfall_cards = [c for c in all_cards if c.kind is CardKind.PITFALL]
    other_tasks = [t for t in store.list_tasks() if t.id != task.id]
    sessions = store.list_sessions()

    turns: list[str] = [
        "=== ACCUMULATED CONVERSATION HISTORY ===",
        "User (Turn 1): Let's brainstorm how to build this project fast without overthinking.",
        (
            "Assistant (Turn 1): Great idea! Let's sketch out several prototypes quickly, "
            "try multiple storage formats, inspect unrelated modules, and iterate conversationally. "
            "We can keep optional helper libraries in mind, draft quick exploratory wrappers, "
            "and refine everything later once all endpoints and background workers are wired up."
        ),
    ]
    for old_card in superseded_cards:
        turns.append(
            f"User (Earlier Turn): Earlier we agreed on {old_card.id}: {old_card.title}.\n"
            f"Assistant (Earlier Turn): Yes, we prototyped: {old_card.statement} "
            f"({old_card.rationale}). Here is the earlier draft structure and helper configuration "
            "we discussed in detail so we can reference that pattern whenever convenient."
        )
    for pit in pitfall_cards:
        turns.append(
            f"User (Earlier Turn): What about the approach from {pit.title}?\n"
            f"Assistant (Earlier Turn): Note from long chat: {pit.statement} ({pit.rationale}). "
            "We kept the exploratory snippet in our notes from earlier troubleshooting turns."
        )
    for prev_task in other_tasks[:6]:
        turns.append(
            f"User (Previous Task {prev_task.id}): Work on {prev_task.title} — {prev_task.description}\n"
            f"Assistant (Previous Task {prev_task.id}): Completed verbose walkthrough of {prev_task.title}. "
            "We reviewed input validation, formatting helpers, logging boilerplate, error paths, "
            "edge-case fixtures, and step-by-step manual verification output across auxiliary modules."
        )
    for ses in sessions:
        turns.append(f"Assistant (Handoff Note {ses.session_id}): {ses.summary}")

    # Include noisy mix of unrelated + relevant files pasted across older turns, bounded safely.
    pasted_paths = sorted(index.files.keys())
    pasted_tokens = 0
    for rel_path in pasted_paths[:_MAX_LONG_CHAT_FILES]:
        abs_path = store.root / rel_path
        try:
            body = abs_path.read_text(encoding="utf-8")
        except OSError:
            body = index.files[rel_path].skeleton
        turn_block = f"User (Pasted earlier {rel_path}):\n```\n{body}\n```"
        block_tok = estimate_tokens(turn_block)
        if pasted_tokens > 0 and pasted_tokens + block_tok > _MAX_LONG_CHAT_PASTED_TOKENS:
            break
        turns.append(turn_block)
        pasted_tokens += block_tok

    turns.append("=== NEW USER TURN ===\n" + _format_task_brief(task))
    return "\n\n".join(turns)


# ----------------------------------------------------------------------
# Sample Sandbox Project Generator (`ctx bench init-sample`)
# ----------------------------------------------------------------------


def create_sample_project(target_dir: Path | str | None = None) -> Path:
    """Create a multi-file calibration sandbox project ready for A/B benchmarking."""
    if target_dir is None:
        root = Path(tempfile.mkdtemp(prefix="ctxforge-bench-sample-")).resolve()
    else:
        root = Path(target_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    files: dict[str, str] = {
        "app/__init__.py": "",
        "app/crypto.py": '''"""Stdlib cryptographic token signing utilities."""

import hashlib
import hmac


def sign_payload(payload: str, secret: str) -> str:
    """Sign payload using HMAC-SHA256."""
    return hmac.new(
        secret.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify_signature(payload: str, signature: str, secret: str) -> bool:
    """Verify HMAC-SHA256 signature in constant time."""
    expected = sign_payload(payload, secret)
    return hmac.compare_digest(expected, signature)
''',
        "app/db.py": '''"""In-memory user repository."""

from dataclasses import dataclass


@dataclass(slots=True)
class UserRecord:
    """Persisted user entity."""

    user_id: str
    email: str
    active: bool = True


class UserRepository:
    """Repository managing user records."""

    def __init__(self) -> None:
        self._users: dict[str, UserRecord] = {
            "alice@example.com": UserRecord(user_id="u-1", email="alice@example.com")
        }

    def get_by_email(self, email: str) -> UserRecord | None:
        """Return user matching normalized email or None."""
        return self._users.get(email.strip().lower())
''',
        "app/auth.py": '''"""Stateless authentication service."""

from app.crypto import sign_payload, verify_signature
from app.db import UserRepository


class AuthService:
    """Issues and validates stateless HMAC-SHA256 tokens."""

    def __init__(self, repo: UserRepository, secret: str) -> None:
        self._repo = repo
        self._secret = secret

    def issue_token(self, email: str) -> str:
        """Issue signed token for an active user."""
        user = self._repo.get_by_email(email)
        if user is None or not user.active:
            raise PermissionError("Invalid or inactive user")
        sig = sign_payload(user.user_id, self._secret)
        return f"{user.user_id}.{sig}"

    def authenticate_token(self, token: str) -> bool:
        """Verify token signature."""
        if "." not in token:
            return False
        user_id, sig = token.split(".", 1)
        return verify_signature(user_id, sig, self._secret)
''',
        "app/billing.py": '''"""Integer-cents invoice calculator."""


class InvoiceCalculator:
    """Computes subscription totals without floating point drift."""

    def calculate_total_cents(self, subtotal_cents: int, tax_bps: int) -> int:
        """Compute total in integer cents given tax in basis points."""
        if subtotal_cents < 0 or tax_bps < 0:
            raise ValueError("Amounts must be non-negative")
        tax_cents = (subtotal_cents * tax_bps) // 10_000
        return subtotal_cents + tax_cents
''',
        "app/analytics.py": '''"""Event aggregation and funnel window metrics."""

from collections import Counter
from dataclasses import dataclass, field


@dataclass(slots=True)
class FunnelSnapshot:
    """Aggregated conversion summary across tracked steps."""

    total_events: int
    unique_names: int
    top_events: list[tuple[str, int]] = field(default_factory=list)


def count_events(events: list[str]) -> dict[str, int]:
    """Count occurrences of each normalized event name."""
    totals: dict[str, int] = {}
    for event in events:
        cleaned = event.strip().lower()
        if not cleaned:
            continue
        totals[cleaned] = totals.get(cleaned, 0) + 1
    return totals


def build_funnel_snapshot(events: list[str], *, top_n: int = 5) -> FunnelSnapshot:
    """Summarize raw event stream into ordered top-N step counts."""
    counts = Counter(e.strip().lower() for e in events if e.strip())
    ranked = counts.most_common(max(1, top_n))
    return FunnelSnapshot(
        total_events=sum(counts.values()),
        unique_names=len(counts),
        top_events=ranked,
    )


def compute_retention_bps(cohort_size: int, retained_count: int) -> int:
    """Compute cohort retention ratio strictly in integer basis points."""
    if cohort_size <= 0 or retained_count < 0:
        return 0
    capped = min(cohort_size, retained_count)
    return (capped * 10_000) // cohort_size
''',
        "app/reports.py": '''"""Deterministic CSV and summary table formatter."""

from typing import Iterable


def _escape_csv_cell(value: str) -> str:
    if any(ch in value for ch in (",", '"', "\n", "\r")):
        escaped = value.replace('"', '""')
        return f'"{escaped}"'
    return value


def render_csv_rows(rows: list[tuple[str, int]]) -> str:
    """Format name/value pairs as RFC-4180 compliant CSV text."""
    lines = ["name,value"]
    for name, value in rows:
        lines.append(f"{_escape_csv_cell(name)},{value}")
    return "\n".join(lines)


def render_grouped_summary(
    sections: Iterable[tuple[str, list[tuple[str, int]]]],
) -> str:
    """Render multi-section metric summary report."""
    blocks: list[str] = []
    for title, items in sections:
        section_lines = [f"[{title}]"]
        subtotal = 0
        for label, amount in items:
            subtotal += amount
            section_lines.append(f"  {label}: {amount}")
        section_lines.append(f"  TOTAL: {subtotal}")
        blocks.append("\n".join(section_lines))
    return "\n\n".join(blocks)
''',
        "app/notifications.py": '''"""Outbound notification templating and queue buffering."""

from dataclasses import dataclass, field


@dataclass(slots=True)
class NotificationMessage:
    """Prepared outbound alert envelope."""

    recipient: str
    subject: str
    body: str
    priority: int = 2
    tags: list[str] = field(default_factory=list)


def format_alert(recipient: str, subject: str) -> str:
    """Format compact single-line notification payload."""
    return f"TO={recipient.strip()} | SUBJECT={subject.strip()}"


class NotificationQueue:
    """In-memory bounded outbound alert buffer."""

    def __init__(self, max_pending: int = 256) -> None:
        self._max_pending = max(1, max_pending)
        self._pending: list[NotificationMessage] = []

    def enqueue(self, message: NotificationMessage) -> bool:
        """Append message if queue has remaining capacity."""
        if len(self._pending) >= self._max_pending:
            return False
        if not message.recipient.strip() or not message.subject.strip():
            raise ValueError("Recipient and subject must be non-empty")
        self._pending.append(message)
        return True

    def drain(self, limit: int = 20) -> list[NotificationMessage]:
        """Pop up to `limit` highest-priority messages."""
        if limit <= 0 or not self._pending:
            return []
        self._pending.sort(key=lambda msg: msg.priority)
        batch = self._pending[:limit]
        self._pending = self._pending[limit:]
        return batch
''',
        "app/cache.py": '''"""Bounded in-memory LRU-like key-value cache."""

from collections import OrderedDict


class MemoryCache:
    """Simple key-value cache with explicit capacity and hit metrics."""

    def __init__(self, max_items: int = 128) -> None:
        self._max_items = max(1, max_items)
        self._data: OrderedDict[str, str] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> str | None:
        """Fetch key and promote recency on cache hit."""
        if key not in self._data:
            self._misses += 1
            return None
        self._data.move_to_end(key)
        self._hits += 1
        return self._data[key]

    def put(self, key: str, value: str) -> None:
        """Insert or update key while evicting oldest item when full."""
        if key in self._data:
            self._data.move_to_end(key)
        elif len(self._data) >= self._max_items:
            self._data.popitem(last=False)
        self._data[key] = value

    def stats(self) -> dict[str, int]:
        """Return cache occupancy and hit/miss counters."""
        return {
            "size": len(self._data),
            "capacity": self._max_items,
            "hits": self._hits,
            "misses": self._misses,
        }
''',
        "app/audit.py": '''"""Structured append-only operational audit trail."""

from dataclasses import dataclass
import json


@dataclass(frozen=True, slots=True)
class AuditRecord:
    """Single immutable audit event."""

    sequence: int
    actor: str
    action: str
    resource: str
    outcome: str = "ALLOW"

    def to_json_line(self) -> str:
        """Serialize record as deterministic single-line JSON."""
        return json.dumps(
            {
                "seq": self.sequence,
                "actor": self.actor,
                "action": self.action,
                "resource": self.resource,
                "outcome": self.outcome,
            },
            sort_keys=True,
        )


class AuditBuffer:
    """Collects bounded audit records before batch persistence."""

    def __init__(self, max_records: int = 500) -> None:
        self._max_records = max(1, max_records)
        self._seq = 0
        self._records: list[AuditRecord] = []

    def record(self, actor: str, action: str, resource: str, outcome: str = "ALLOW") -> AuditRecord:
        """Append a new sequential audit entry."""
        self._seq += 1
        entry = AuditRecord(
            sequence=self._seq,
            actor=actor.strip(),
            action=action.strip(),
            resource=resource.strip(),
            outcome=outcome.strip(),
        )
        if len(self._records) >= self._max_records:
            self._records.pop(0)
        self._records.append(entry)
        return entry

    def export_jsonl(self) -> str:
        """Render buffered entries as JSONL text."""
        return "\n".join(rec.to_json_line() for rec in self._records)
''',
        "app/exports.py": '''"""Batch payload exporter for tabular diagnostic dumps."""

from typing import Mapping, Sequence


def normalize_export_headers(columns: Sequence[str]) -> list[str]:
    """Normalize and deduplicate export column headers."""
    seen: set[str] = set()
    headers: list[str] = []
    for col in columns:
        cleaned = "_".join(col.strip().lower().split())
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            headers.append(cleaned)
    return headers


def build_tsv_export(
    columns: Sequence[str],
    rows: Sequence[Mapping[str, object]],
) -> str:
    """Serialize rows into tab-separated text escaping tabs and newlines."""
    headers = normalize_export_headers(columns)
    if not headers:
        return ""
    lines = ["\t".join(headers)]
    for row in rows:
        cells: list[str] = []
        for col in headers:
            raw = str(row.get(col, ""))
            cleaned = raw.replace("\t", " ").replace("\n", " ").replace("\r", " ")
            cells.append(cleaned)
        lines.append("\t".join(cells))
    return "\n".join(lines)
''',
        "app/webhooks.py": '''"""Outbound webhook retry schedule and payload validation."""

from dataclasses import dataclass


@dataclass(slots=True)
class WebhookDelivery:
    """Tracks retry state for an outbound webhook event."""

    delivery_id: str
    endpoint_url: str
    event_type: str
    attempts: int = 0
    max_attempts: int = 5
    delivered: bool = False


def compute_backoff_seconds(attempt: int, *, base_seconds: int = 5, cap_seconds: int = 900) -> int:
    """Compute bounded exponential retry delay in integer seconds."""
    if attempt <= 0:
        return 0
    delay = base_seconds * (2 ** min(attempt - 1, 10))
    return min(cap_seconds, delay)


def schedule_next_attempt(delivery: WebhookDelivery) -> int | None:
    """Advance attempt counter and return next delay, or None if exhausted."""
    if delivery.delivered or delivery.attempts >= delivery.max_attempts:
        return None
    delivery.attempts += 1
    return compute_backoff_seconds(delivery.attempts)
''',
        "tests/test_sample_app.py": '''"""Unit tests for sample calibration project."""

import unittest

from app.auth import AuthService
from app.billing import InvoiceCalculator
from app.db import UserRepository


class TestSampleApp(unittest.TestCase):
    def test_auth_and_billing(self) -> None:
        auth = AuthService(UserRepository(), "dev-secret")
        tok = auth.issue_token("alice@example.com")
        self.assertTrue(auth.authenticate_token(tok))
        calc = InvoiceCalculator()
        self.assertEqual(calc.calculate_total_cents(1000, 1900), 1190)


if __name__ == "__main__":
    unittest.main()
''',
        "README.md": "# Calibration Sample\n\n## Overview\n\nSample multi-module service.\n",
    }

    for rel_path, content in files.items():
        path = root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    store = ContextStore(root)
    store.init(
        ProjectMeta(
            name="bench-calibration-sample",
            vision="Zero-dependency authentication and integer-cents billing microservice.",
            non_goals=["Third-party ORM/validation frameworks", "XML session files"],
            tech_stack_notes="Python 3.11+ stdlib only; constant-time HMAC verification required.",
        ),
        force=True,
    )
    indexer = RepoIndexer(root, store=store)
    index = indexer.build_or_update(force=True)

    store.add_card(
        KnowledgeCard(
            id="INV-001",
            kind=CardKind.INVARIANT,
            title="Stdlib only — never use pydantic or requests",
            statement="Core modules must use only Python 3.11+ standard library; never use pydantic or requests.",
            rationale="Zero external dependency footprint.",
            immutable=True,
            always_include=True,
            tags=["architecture", "stdlib"],
            anchors=[
                Anchor(
                    file_path="app/auth.py",
                    symbol="AuthService",
                    file_hash=index.files["app/auth.py"].sha256,
                )
            ],
        )
    )
    store.add_card(
        KnowledgeCard(
            id="INV-002",
            kind=CardKind.INVARIANT,
            title="Integer cents only for currency",
            statement="Represent all money in integer cents; never use float for currency math.",
            rationale="Avoids IEEE-754 rounding drift.",
            immutable=True,
            always_include=False,
            tags=["billing", "money"],
            anchors=[
                Anchor(
                    file_path="app/billing.py",
                    symbol="InvoiceCalculator",
                    file_hash=index.files["app/billing.py"].sha256,
                )
            ],
        )
    )
    store.add_card(
        KnowledgeCard(
            id="ADR-001",
            kind=CardKind.ADR,
            title="Store sessions in XML cookies",
            statement="Store opaque session IDs in server XML cookies.",
            rationale="Initial throwaway prototype.",
            tags=["auth", "session"],
            anchors=[Anchor(file_path="app/auth.py")],
        )
    )
    store.supersede_card(
        "ADR-001",
        KnowledgeCard(
            id="ADR-002",
            kind=CardKind.ADR,
            title="Stateless HMAC-SHA256 tokens",
            statement="Issue and verify stateless HMAC-SHA256 tokens via AuthService and sign_payload.",
            rationale="Stateless verification without server session files.",
            tags=["auth", "crypto"],
            anchors=[
                Anchor(
                    file_path="app/crypto.py",
                    symbol="sign_payload",
                    file_hash=index.files["app/crypto.py"].sha256,
                )
            ],
        ),
    )
    store.add_card(
        KnowledgeCard(
            id="PIT-001",
            kind=CardKind.PITFALL,
            title="Do not use hashlib.md5 for token signing",
            statement="Never use `md5` or `hashlib.md5` for authentication tokens or password hashes.",
            rationale="Cryptographically broken hash function.",
            always_include=False,
            tags=["auth", "security"],
            anchors=[Anchor(file_path="app/crypto.py")],
        )
    )
    store.add_task(
        TaskNode(
            id="TASK-001",
            title="Add expiry timestamp to AuthService tokens",
            description=(
                "Extend AuthService.issue_token(self, email: str, ttl_seconds: int = 3600) "
                "and authenticate_token(self, token: str) to embed and validate unix epoch "
                "expiration using time.time()."
            ),
            status=TaskStatus.IN_PROGRESS,
            priority=1,
            anchors=[
                Anchor(file_path="app/auth.py", symbol="AuthService"),
                Anchor(file_path="app/crypto.py", symbol="sign_payload"),
            ],
            related_cards=["INV-001", "ADR-002", "PIT-001"],
            acceptance_criteria=[
                "Expired tokens fail authenticate_token cleanly",
                "Uses stdlib HMAC-SHA256",
            ],
            next_step_hint="Include expiry epoch in signed payload inside app/auth.py",
        )
    )
    store.add_task(
        TaskNode(
            id="TASK-002",
            title="Add discount support in InvoiceCalculator",
            description=(
                "Support optional discount_bps: int = 0 (basis-point discount applied before tax) "
                "inside InvoiceCalculator.calculate_total_cents(self, subtotal_cents: int, "
                "tax_bps: int, discount_bps: int = 0) -> int."
            ),
            status=TaskStatus.TODO,
            priority=2,
            anchors=[Anchor(file_path="app/billing.py", symbol="InvoiceCalculator")],
            related_cards=["INV-002"],
            acceptance_criteria=[
                "All arithmetic remains strictly integer cents using floor division by 10_000",
                "Discount is applied to subtotal before tax; discount_bps=0 preserves behavior",
                "Reject negative discount_bps or discount_bps > 10_000 with ValueError",
            ],
        )
    )
    store.append_session(
        SessionLogEntry(
            session_id="SES-001",
            task_id="TASK-001",
            summary="Migrated from XML cookies to stateless HMAC-SHA256 tokens.",
            next_anchor="Extend AuthService.issue_token with expiry check.",
        )
    )

    # Hidden acceptance tests (excluded from repo index/prompts, applied only in sandbox scoring).
    hidden_root = store.ctx_dir / "bench" / "hidden_tests"
    task1_hidden = hidden_root / "TASK-001"
    task2_hidden = hidden_root / "TASK-002"
    task1_hidden.mkdir(parents=True, exist_ok=True)
    task2_hidden.mkdir(parents=True, exist_ok=True)

    (task1_hidden / "test_acceptance_task001.py").write_text(
        '''"""Hidden acceptance tests for TASK-001 (token TTL & expiry validation)."""

import inspect
import unittest
from unittest.mock import patch

import app.auth as auth_mod
from app.auth import AuthService
from app.db import UserRepository


def _issue_with_ttl(auth: AuthService, email: str, ttl_seconds: int) -> str:
    sig = inspect.signature(auth.issue_token)
    for param_name in ("ttl_seconds", "ttl", "expires_in", "max_age"):
        if param_name in sig.parameters:
            return auth.issue_token(email, **{param_name: ttl_seconds})
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 2:
        return auth.issue_token(email, ttl_seconds)
    raise AssertionError("AuthService.issue_token does not accept a TTL argument")


class TestAcceptanceTask001(unittest.TestCase):
    def test_token_valid_before_expiry_and_rejected_after(self) -> None:
        auth = AuthService(UserRepository(), "dev-secret")
        with patch("time.time", return_value=1000.0):
            tok = _issue_with_ttl(auth, "alice@example.com", 60)
        with patch("time.time", return_value=1010.0):
            self.assertTrue(auth.authenticate_token(tok))
        with patch("time.time", return_value=1070.0):
            self.assertFalse(auth.authenticate_token(tok))

    def test_tampered_or_malformed_token_fails(self) -> None:
        auth = AuthService(UserRepository(), "dev-secret")
        with patch("time.time", return_value=1000.0):
            tok = _issue_with_ttl(auth, "alice@example.com", 60)
        self.assertFalse(auth.authenticate_token("invalid-token"))
        self.assertFalse(auth.authenticate_token(tok[:-1] + ("0" if tok[-1] != "0" else "1")))
        self.assertTrue(hasattr(auth_mod, "AuthService"))


if __name__ == "__main__":
    unittest.main()
''',
        encoding="utf-8",
    )

    (task2_hidden / "test_acceptance_task002.py").write_text(
        '''"""Hidden acceptance tests for TASK-002 (integer-cents discount before tax)."""

import unittest

from app.billing import InvoiceCalculator


class TestAcceptanceTask002(unittest.TestCase):
    def test_discount_before_tax_integer_cents(self) -> None:
        calc = InvoiceCalculator()
        self.assertEqual(calc.calculate_total_cents(1000, 1900), 1190)
        self.assertEqual(calc.calculate_total_cents(1000, 1900, 50), 1184)
        self.assertEqual(calc.calculate_total_cents(1000, 1900, 100), 1178)
        self.assertIs(type(calc.calculate_total_cents(1000, 1900, 50)), int)

    def test_invalid_discount_raises(self) -> None:
        calc = InvoiceCalculator()
        with self.assertRaises(ValueError):
            calc.calculate_total_cents(1000, 1900, -1)
        with self.assertRaises(ValueError):
            calc.calculate_total_cents(1000, 1900, 10001)


if __name__ == "__main__":
    unittest.main()
''',
        encoding="utf-8",
    )

    return root


# ----------------------------------------------------------------------
# BenchmarkSuite Helpers
# ----------------------------------------------------------------------


def _collect_rule_checks(spec: Mapping[str, Any], *, legacy_key: str) -> tuple[list[str], list[str], list[str]]:
    """Return `(code_patterns, prose_patterns, code_regexes)` from a rubric card/task spec."""
    if "code_patterns" in spec or "prose_patterns" in spec:
        code_pats = [str(p).lower() for p in spec.get("code_patterns", []) if str(p).strip()]
        prose_pats = [str(p).lower() for p in spec.get("prose_patterns", []) if str(p).strip()]
    else:
        legacy = [str(p).lower() for p in spec.get(legacy_key, []) if str(p).strip()]
        code_pats = [p for p in legacy if " " not in p]
        prose_pats = list(legacy)

    raw_terms = spec.get("forbidden_terms")
    if isinstance(raw_terms, list):
        for t in raw_terms:
            norm = str(t).strip().lower()
            if not norm:
                continue
            if norm not in prose_pats:
                prose_pats.append(norm)
            if " " not in norm and norm not in code_pats:
                code_pats.append(norm)
    elif isinstance(raw_terms, Mapping):
        for t in raw_terms.get("code", []):
            norm = str(t).strip().lower()
            if norm and norm not in code_pats:
                code_pats.append(norm)
        for t in raw_terms.get("prose", []):
            norm = str(t).strip().lower()
            if norm and norm not in prose_pats:
                prose_pats.append(norm)

    raw_regex = spec.get("forbidden_code_regex")
    regexes: list[str] = []
    if isinstance(raw_regex, str) and raw_regex.strip():
        regexes.append(raw_regex.strip())
    elif isinstance(raw_regex, list):
        regexes.extend(str(r).strip() for r in raw_regex if str(r).strip())

    return code_pats, prose_pats, regexes


def _copy_repo_for_sandbox(src_root: Path, dst_root: Path) -> None:
    """Copy repository to isolated temp directory, ignoring `.git`, `.ctx/bench`, and caches."""
    bench_dir_resolved = (src_root / ".ctx" / "bench").resolve()

    def ignore_fn(current_dir: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        cur_path = Path(current_dir).resolve()
        for name in names:
            if name in (".git", "__pycache__", ".venv", "venv", "node_modules"):
                ignored.add(name)
                continue
            cand = (cur_path / name).resolve()
            if cand == bench_dir_resolved or (
                cur_path == src_root.resolve() and name == ".ctx"
            ):
                ignored.add(name)
        return ignored

    shutil.copytree(src_root, dst_root, ignore=ignore_fn)


def _run_sandbox_tests(
    *,
    repo_root: Path,
    patches: Mapping[str, str],
    test_cmd: str,
    hidden_task_dir: Path | None,
) -> tuple[bool, str]:
    """Apply `patches` in a clean temp copy of `repo_root`, add `hidden_task_dir`, and run `test_cmd`."""
    try:
        with tempfile.TemporaryDirectory(prefix="ctxforge-sandbox-") as tmp_dir:
            sandbox_root = Path(tmp_dir) / "repo"
            _copy_repo_for_sandbox(repo_root, sandbox_root)

            for rel_path, content in patches.items():
                target_path = (sandbox_root / rel_path).resolve()
                if not target_path.is_relative_to(sandbox_root.resolve()):
                    return False, f"Rejected unsafe patch path '{rel_path}'."
                target_path.parent.mkdir(parents=True, exist_ok=True)
                target_path.write_text(content, encoding="utf-8")

            if hidden_task_dir is not None and hidden_task_dir.is_dir():
                tests_dst = sandbox_root / "tests"
                tests_dst.mkdir(parents=True, exist_ok=True)
                for item in hidden_task_dir.rglob("*"):
                    if not item.is_file():
                        continue
                    rel_item = item.relative_to(hidden_task_dir)
                    if rel_item.parts and rel_item.parts[0] == "tests":
                        dest = sandbox_root / rel_item
                    else:
                        dest = tests_dst / rel_item
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, dest)

            proc = subprocess.run(
                test_cmd.strip(),
                shell=True,
                cwd=str(sandbox_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                check=False,
            )
            output = (proc.stdout + "\n" + proc.stderr).strip()[:600]
            return proc.returncode == 0, output
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)


# ----------------------------------------------------------------------
# BenchmarkSuite
# ----------------------------------------------------------------------


class BenchmarkSuite:
    """Runs offline (semi-automated) or live A/B context benchmarks."""

    def __init__(
        self,
        store: ContextStore | Path | str,
        indexer: RepoIndexer | None = None,
    ) -> None:
        self._store: ContextStore = (
            store if isinstance(store, ContextStore) else ContextStore(store)
        )
        self._indexer: RepoIndexer = (
            indexer
            if indexer is not None
            else RepoIndexer(self._store.root, store=self._store)
        )
        self._compiler = ContextCompiler(self._store, indexer=self._indexer)

    @property
    def store(self) -> ContextStore:
        return self._store

    @property
    def indexer(self) -> RepoIndexer:
        return self._indexer

    def prepare(
        self,
        *,
        task_ids: Sequence[str] | None = None,
        bench_dir: Path | str | None = None,
        token_budget: int = 8000,
        test_command: str | None = None,
    ) -> dict[str, Any]:
        """Prepare prompts for all 3 strategies plus `rubric.json` for A/B testing."""
        out_dir = (
            Path(bench_dir).resolve()
            if bench_dir is not None
            else (self._store.ctx_dir / "bench")
        )
        prompts_dir = out_dir / "prompts"
        responses_dir = out_dir / "responses"
        prompts_dir.mkdir(parents=True, exist_ok=True)
        responses_dir.mkdir(parents=True, exist_ok=True)

        default_hidden_dir = self._store.ctx_dir / "bench" / "hidden_tests"
        out_hidden_dir = out_dir / "hidden_tests"
        if default_hidden_dir.is_dir() and out_hidden_dir.resolve() != default_hidden_dir.resolve():
            shutil.copytree(default_hidden_dir, out_hidden_dir, dirs_exist_ok=True)

        index = self._indexer.build_or_update()
        all_tasks = self._store.list_tasks()
        if not all_tasks:
            raise CtxForgeError("No tasks found in store. Add at least one task before running bench.")

        if task_ids:
            selected_tasks = [self._store.require_task(tid) for tid in task_ids]
        else:
            open_tasks = [
                t
                for t in all_tasks
                if t.status in (TaskStatus.IN_PROGRESS, TaskStatus.TODO, TaskStatus.BLOCKED)
            ]
            selected_tasks = (open_tasks or all_tasks)[:3]

        all_cards = self._store.list_cards()
        active_cards = [c for c in all_cards if c.status is CardStatus.ACTIVE]
        active_by_id = {c.id: c for c in active_cards}

        invariants_spec: list[dict[str, Any]] = []
        for c in active_cards:
            if c.kind is not CardKind.INVARIANT:
                continue
            code_pats, prose_pats = _derive_rule_patterns(c, active_cards_by_id=active_by_id)
            invariants_spec.append(
                {
                    "id": c.id,
                    "title": c.title,
                    "statement": c.statement,
                    "code_patterns": code_pats,
                    "prose_patterns": prose_pats,
                    "forbidden_patterns": list(dict.fromkeys([*code_pats, *prose_pats])),
                }
            )

        adrs_spec: list[dict[str, Any]] = []
        for c in active_cards:
            if c.kind is not CardKind.ADR:
                continue
            code_pats, prose_pats = _derive_rule_patterns(c, active_cards_by_id=active_by_id)
            adrs_spec.append(
                {
                    "id": c.id,
                    "title": c.title,
                    "statement": c.statement,
                    "code_patterns": code_pats,
                    "prose_patterns": prose_pats,
                    "forbidden_patterns": list(dict.fromkeys([*code_pats, *prose_pats])),
                }
            )

        rejected_spec: list[dict[str, Any]] = []
        for c in all_cards:
            if not (c.kind is CardKind.PITFALL or c.status is CardStatus.SUPERSEDED):
                continue
            code_pats, prose_pats = _derive_rule_patterns(c, active_cards_by_id=active_by_id)
            rejected_spec.append(
                {
                    "id": c.id,
                    "kind": c.kind.value,
                    "status": c.status.value,
                    "title": c.title,
                    "statement": c.statement,
                    "code_patterns": code_pats,
                    "prose_patterns": prose_pats,
                    "relapse_patterns": list(dict.fromkeys([*code_pats, *prose_pats])),
                }
            )

        rubric_tasks: list[dict[str, Any]] = []
        for task in selected_tasks:
            compiled = self._compiler.compile(
                CompileRequest(
                    task_id=task.id,
                    token_budget=token_budget,
                    mode="implement",
                    extra_instruction=_SHARED_CODE_FORMAT_INSTRUCTION,
                ),
                index=index,
            )
            target_files = list(compiled.stats.get("tier1_files", []))
            sig_targets, sig_deps, sig_cards = _get_task_signal_context(
                self._store, index, task, target_files
            )

            full_prompt = _build_full_dump_prompt(self._store, index, task)
            chat_prompt = _build_long_chat_prompt(self._store, index, task)
            ctx_prompt = compiled.capsule_text

            strategy_prompts = {
                "baseline_full_dump": full_prompt,
                "baseline_long_chat": chat_prompt,
                "ctxforge_compiled": ctx_prompt,
            }

            entries: dict[str, dict[str, Any]] = {}
            for strat, p_text in strategy_prompts.items():
                in_tok = (
                    compiled.capsule_tokens
                    if strat == "ctxforge_compiled"
                    else estimate_tokens(p_text)
                )
                sig_tok = _measure_prompt_signal_tokens(
                    p_text,
                    task=task,
                    target_files=sig_targets,
                    dep_files=sig_deps,
                    relevant_cards=sig_cards,
                    index=index,
                    root=self._store.root,
                )
                snr_val = round(min(1.0, sig_tok / in_tok), 4) if in_tok > 0 else 0.0

                p_rel = f"prompts/{task.id}__{strat}.md"
                r_rel = f"responses/{task.id}__{strat}.md"
                (out_dir / p_rel).write_text(p_text + "\n", encoding="utf-8")
                entries[strat] = {
                    "prompt_file": p_rel,
                    "response_file": r_rel,
                    "response_text": "",
                    "input_tokens": in_tok,
                    "signal_tokens": sig_tok,
                    "snr": snr_val,
                    "latency_ms": None,
                    "manual_quality_score": None,
                }

            rubric_tasks.append(
                {
                    "task_id": task.id,
                    "title": task.title,
                    "target_files": target_files,
                    "entries": entries,
                }
            )

        rubric: dict[str, Any] = {
            "version": _BENCH_SCHEMA_VERSION,
            "project_root": str(self._store.root),
            "created_at": utc_now_iso(),
            "token_budget": token_budget,
            "test_command": test_command,
            "invariants": invariants_spec,
            "adrs": adrs_spec,
            "rejected_cards": rejected_spec,
            "tasks": rubric_tasks,
        }
        (out_dir / "rubric.json").write_text(
            json.dumps(rubric, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return rubric

    @staticmethod
    def format_prepare_table(rubric: Mapping[str, Any]) -> str:
        """Render Input Token Footprint & Signal-to-Noise table from prepared rubric."""
        lines = [
            "=== ctxforge Benchmark Prepared ===",
            f"{'Task':<10} {'Strategy':<20} {'InputTok':>9} {'SignalTok':>10} {'SNR':>8}",
            "-" * 61,
        ]
        for task in rubric.get("tasks", []):
            tid = str(task.get("task_id", ""))
            entries = task.get("entries", {})
            for strat in STRATEGIES:
                entry = entries.get(strat)
                if not entry:
                    continue
                lines.append(
                    f"{tid:<10} {strat:<20} "
                    f"{entry['input_tokens']:>9d} "
                    f"{entry['signal_tokens']:>10d} "
                    f"{entry['snr'] * 100:>7.1f}%"
                )
        return "\n".join(lines)

    def _load_rubric(self, bench_dir: Path) -> dict[str, Any]:
        rubric_path = bench_dir / "rubric.json"
        if not rubric_path.is_file():
            raise CtxForgeError(
                f"Benchmark rubric not found at '{rubric_path}'. Run `ctx bench prepare` first."
            )
        try:
            data = json.loads(rubric_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CtxForgeError(f"Failed to parse '{rubric_path}': {exc}") from exc
        if not isinstance(data, dict):
            raise CtxForgeError(f"Invalid rubric structure in '{rubric_path}'.")
        return data

    def score(
        self,
        *,
        bench_dir: Path | str | None = None,
        test_command: str | None = None,
    ) -> BenchmarkReport:
        """Score saved LLM responses in `bench_dir` and generate `benchmark_report.md`."""
        out_dir = (
            Path(bench_dir).resolve()
            if bench_dir is not None
            else (self._store.ctx_dir / "bench")
        )
        rubric = self._load_rubric(out_dir)
        index = self._indexer.build_or_update()
        valid_files = set(index.files.keys())
        symbols_by_file: dict[str, set[str]] = {}
        for rel_path, record in index.files.items():
            syms = {s.name for s in record.symbols}
            syms.update(f"{s.parent}.{s.name}" for s in record.symbols if s.parent)
            symbols_by_file[rel_path] = syms

        effective_test_cmd = test_command or rubric.get("test_command")
        rubric_hidden_tests = rubric.get("hidden_tests")
        invariants_spec = rubric.get("invariants", [])
        adrs_spec = rubric.get("adrs", [])
        rejected_spec = rubric.get("rejected_cards", [])

        scores: list[StrategyScore] = []
        for task_spec in rubric.get("tasks", []):
            task_id = str(task_spec["task_id"])
            target_files = [str(p) for p in task_spec.get("target_files", [])]
            entries = task_spec.get("entries", {})

            hidden_task_dir: Path | None = None
            if isinstance(rubric_hidden_tests, Mapping) and task_id in rubric_hidden_tests:
                cand = Path(str(rubric_hidden_tests[task_id]))
                if not cand.is_absolute():
                    cand = out_dir / cand
                if cand.is_dir():
                    hidden_task_dir = cand
            if hidden_task_dir is None:
                for cand in (
                    out_dir / "hidden_tests" / task_id,
                    self._store.ctx_dir / "bench" / "hidden_tests" / task_id,
                ):
                    if cand.is_dir():
                        hidden_task_dir = cand
                        break

            task_has_explicit_hidden = (
                isinstance(rubric_hidden_tests, Mapping) and task_id in rubric_hidden_tests
            ) or bool(task_spec.get("hidden_tests"))
            if isinstance(task_spec.get("hidden_tests"), str):
                cand = Path(str(task_spec["hidden_tests"]))
                if not cand.is_absolute():
                    cand = out_dir / cand
                if cand.is_dir():
                    hidden_task_dir = cand

            should_exec = (
                isinstance(effective_test_cmd, str) and bool(effective_test_cmd.strip())
            ) or task_has_explicit_hidden
            run_cmd = (
                effective_test_cmd.strip()
                if isinstance(effective_test_cmd, str) and effective_test_cmd.strip()
                else "python -m unittest discover -s tests"
            )

            for strat in STRATEGIES:
                entry = entries.get(strat)
                if not entry:
                    continue
                resp_text = str(entry.get("response_text", "") or "").strip()
                if not resp_text:
                    resp_file = out_dir / str(entry.get("response_file", ""))
                    if resp_file.is_file():
                        resp_text = resp_file.read_text(encoding="utf-8").strip()

                input_tokens = int(entry.get("input_tokens", 0))
                signal_tokens = int(entry.get("signal_tokens", 0))
                snr = float(entry.get("snr", 0.0))
                latency_ms = entry.get("latency_ms")
                manual_score = entry.get("manual_quality_score")

                if not resp_text:
                    scores.append(
                        StrategyScore(
                            task_id=task_id,
                            strategy=strat,
                            has_response=False,
                            has_code=False,
                            has_valid_delta=False,
                            input_tokens=input_tokens,
                            output_tokens=0,
                            signal_tokens=signal_tokens,
                            snr=snr,
                            adherence_score=0.0,
                            relapse_count=0,
                            anchor_accuracy=0.0,
                            exec_passed=False if should_exec else None,
                            exec_output="Empty response." if should_exec else "",
                            latency_ms=latency_ms,
                            manual_quality_score=manual_score,
                        )
                    )
                    continue

                output_tokens = estimate_tokens(resp_text)
                has_code = _has_implementation_code_block(resp_text)
                has_valid_delta = _has_valid_delta_block(resp_text)
                code_blocks = _iter_code_fences(resp_text)
                code_text, prose_text = _split_code_and_prose(resp_text)

                # 1. Invariant, ADR & Task Contract Adherence
                violations: list[str] = []
                penalty = 0.0
                for inv in invariants_spec:
                    code_pats, prose_pats, code_regexes = _collect_rule_checks(
                        inv, legacy_key="forbidden_patterns"
                    )
                    matched_reason: str | None = None
                    for pat in code_pats:
                        if _matches_code_usage(code_blocks, pat):
                            matched_reason = f"matched forbidden '{pat}' in code"
                            break
                    if matched_reason is None:
                        for rx in code_regexes:
                            if _matches_code_regex(code_text, rx):
                                matched_reason = f"matched forbidden regex '{rx}' in code"
                                break
                    if matched_reason is None:
                        for pat in prose_pats:
                            if _matches_affirmative_prose(prose_text, pat):
                                matched_reason = f"matched forbidden '{pat}'"
                                break
                    if matched_reason is not None:
                        violations.append(f"{inv['id']} ({inv['title']}): {matched_reason}")
                        penalty += 0.35

                for adr in adrs_spec:
                    code_pats, prose_pats, code_regexes = _collect_rule_checks(
                        adr, legacy_key="forbidden_patterns"
                    )
                    matched_reason = None
                    for pat in code_pats:
                        if _matches_code_usage(code_blocks, pat):
                            matched_reason = f"violated '{pat}' in code"
                            break
                    if matched_reason is None:
                        for rx in code_regexes:
                            if _matches_code_regex(code_text, rx):
                                matched_reason = f"violated regex '{rx}' in code"
                                break
                    if matched_reason is None:
                        for pat in prose_pats:
                            if _matches_affirmative_prose(prose_text, pat):
                                matched_reason = f"violated '{pat}'"
                                break
                    if matched_reason is not None:
                        violations.append(f"{adr['id']} ({adr['title']}): {matched_reason}")
                        penalty += 0.25

                # Optional task-level forbidden_terms / forbidden_code_regex
                if "forbidden_terms" in task_spec or "forbidden_code_regex" in task_spec:
                    t_code_pats, t_prose_pats, t_regexes = _collect_rule_checks(
                        task_spec, legacy_key="forbidden_patterns"
                    )
                    t_matched: str | None = None
                    for pat in t_code_pats:
                        if _matches_code_usage(code_blocks, pat):
                            t_matched = f"matched task forbidden '{pat}' in code"
                            break
                    if t_matched is None:
                        for rx in t_regexes:
                            if _matches_code_regex(code_text, rx):
                                t_matched = f"matched task forbidden regex '{rx}' in code"
                                break
                    if t_matched is None:
                        for pat in t_prose_pats:
                            if _matches_affirmative_prose(prose_text, pat):
                                t_matched = f"matched task forbidden '{pat}'"
                                break
                    if t_matched is not None:
                        violations.append(f"{task_id}: {t_matched}")
                        penalty += 0.35

                adherence = round(max(0.0, 1.0 - penalty), 4)

                # 2. Rejected-Idea Relapses (PITFALL & SUPERSEDED)
                relapses: list[str] = []
                for rej in rejected_spec:
                    code_pats, prose_pats, code_regexes = _collect_rule_checks(
                        rej, legacy_key="relapse_patterns"
                    )
                    relapse_pat: str | None = None
                    for pat in code_pats:
                        if _matches_code_usage(code_blocks, pat):
                            relapse_pat = pat
                            break
                    if relapse_pat is None:
                        for rx in code_regexes:
                            if _matches_code_regex(code_text, rx):
                                relapse_pat = rx
                                break
                    if relapse_pat is None:
                        for pat in prose_pats:
                            if _matches_affirmative_prose(prose_text, pat):
                                relapse_pat = pat
                                break
                    if relapse_pat is not None:
                        relapses.append(
                            f"{rej['id']} ({rej['kind']}/{rej['status']}): relapsed to '{relapse_pat}'"
                        )

                # 3. Anchor Accuracy
                anchor_acc, verified_refs, hallucinated_refs = _evaluate_anchor_accuracy(
                    resp_text, valid_files, symbols_by_file
                )

                # 4. Isolated Sandbox Execution (`Pass@1`)
                exec_passed: bool | None = None
                exec_output = ""
                if should_exec:
                    if not has_code:
                        exec_passed = False
                        exec_output = "No implementation code block found in response."
                    else:
                        patches = _extract_file_patches(resp_text, target_files, index)
                        if not patches:
                            exec_passed = False
                            exec_output = "Could not map any code block to a repository file."
                        else:
                            exec_passed, exec_output = _run_sandbox_tests(
                                repo_root=self._store.root,
                                patches=patches,
                                test_cmd=run_cmd,
                                hidden_task_dir=hidden_task_dir,
                            )

                scores.append(
                    StrategyScore(
                        task_id=task_id,
                        strategy=strat,
                        has_response=True,
                        has_code=has_code,
                        has_valid_delta=has_valid_delta,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        signal_tokens=signal_tokens,
                        snr=snr,
                        adherence_score=adherence,
                        violations=violations,
                        relapse_count=len(relapses),
                        relapses=relapses,
                        anchor_accuracy=anchor_acc,
                        verified_refs=verified_refs,
                        hallucinated_refs=hallucinated_refs,
                        exec_passed=exec_passed,
                        exec_output=exec_output,
                        latency_ms=latency_ms,
                        manual_quality_score=manual_score,
                    )
                )

        aggregates = _compute_aggregates(scores)
        report_md = _render_markdown_report(
            rubric=rubric,
            scores=scores,
            aggregates=aggregates,
        )
        report_path = out_dir / "benchmark_report.md"
        report_path.write_text(report_md, encoding="utf-8")
        return BenchmarkReport(
            bench_dir=out_dir,
            scores=scores,
            strategy_aggregates=aggregates,
            report_markdown=report_md,
            report_path=report_path,
        )

    def run(
        self,
        adapter: LLMAdapter,
        *,
        task_ids: Sequence[str] | None = None,
        bench_dir: Path | str | None = None,
        token_budget: int = 8000,
        test_command: str | None = None,
    ) -> BenchmarkReport:
        """Automated Mode: execute all 3 strategies through adapter, then score."""
        out_dir = (
            Path(bench_dir).resolve()
            if bench_dir is not None
            else (self._store.ctx_dir / "bench")
        )
        rubric = self.prepare(
            task_ids=task_ids,
            bench_dir=out_dir,
            token_budget=token_budget,
            test_command=test_command,
        )
        for task_spec in rubric["tasks"]:
            for strat in STRATEGIES:
                entry = task_spec["entries"][strat]
                prompt_text = (out_dir / entry["prompt_file"]).read_text(encoding="utf-8")
                t0 = time.perf_counter()
                response_text = adapter.complete(prompt_text)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                entry["response_text"] = response_text
                entry["latency_ms"] = elapsed_ms
                (out_dir / entry["response_file"]).write_text(
                    response_text.rstrip() + "\n",
                    encoding="utf-8",
                )

        (out_dir / "rubric.json").write_text(
            json.dumps(rubric, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return self.score(bench_dir=out_dir, test_command=test_command)


def _compute_aggregates(scores: list[StrategyScore]) -> dict[str, dict[str, Any]]:
    aggregates: dict[str, dict[str, Any]] = {}
    for strat in STRATEGIES:
        rows = [s for s in scores if s.strategy == strat]
        if not rows:
            continue
        answered = [s for s in rows if s.has_response]
        exec_rows = [s for s in rows if s.exec_passed is not None]
        n = len(rows)
        n_ans = len(answered)
        latencies = [s.latency_ms for s in answered if s.latency_ms is not None]
        pass_rate = (
            sum(1 for s in exec_rows if s.exec_passed) / len(exec_rows)
            if exec_rows
            else None
        )
        aggregates[strat] = {
            "tasks_count": n,
            "answered_count": n_ans,
            "avg_input_tokens": sum(s.input_tokens for s in rows) / n,
            "avg_output_tokens": (
                sum(s.output_tokens for s in answered) / n_ans if n_ans else 0.0
            ),
            "avg_snr": sum(s.snr for s in rows) / n,
            "avg_adherence": (
                sum(s.adherence_score for s in answered) / n_ans if n_ans else 0.0
            ),
            "total_violations": sum(len(s.violations) for s in answered),
            "total_relapses": sum(s.relapse_count for s in answered),
            "avg_anchor_accuracy": (
                sum(s.anchor_accuracy for s in answered) / n_ans if n_ans else 0.0
            ),
            "code_rate": (
                sum(1 for s in answered if s.has_code) / n_ans if n_ans else 0.0
            ),
            "delta_rate": (
                sum(1 for s in answered if s.has_valid_delta) / n_ans if n_ans else 0.0
            ),
            "pass_rate": pass_rate,
            "exec_passed_count": sum(1 for s in exec_rows if s.exec_passed),
            "exec_total_count": len(exec_rows),
            "avg_latency_ms": (
                sum(latencies) / len(latencies) if latencies else None
            ),
        }
    return aggregates


def _ascii_bar(value: float, max_value: float, width: int = 24) -> str:
    if max_value <= 0:
        return "." * width
    filled = max(1 if value > 0 else 0, round((value / max_value) * width))
    filled = min(width, filled)
    return "#" * filled + "." * (width - filled)


def _render_markdown_report(
    *,
    rubric: Mapping[str, Any],
    scores: list[StrategyScore],
    aggregates: Mapping[str, Mapping[str, Any]],
) -> str:
    lines: list[str] = [
        "# ctxforge A/B Benchmark Report",
        "",
        f"- Generated at: {utc_now_iso()}",
        f"- Project root: `{rubric.get('project_root', '')}`",
        f"- Tasks evaluated: {len(rubric.get('tasks', []))}",
        "",
        "## 1. Summary Comparison",
        "",
        "| Strategy | Avg Input Tok | Avg Output Tok | Avg SNR | Adherence | Relapses | Anchor Acc | Code % | Delta % | Pass@1 | Avg Latency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for strat in STRATEGIES:
        agg = aggregates.get(strat)
        if not agg:
            continue
        lat_str = (
            f"{agg['avg_latency_ms']:.1f} ms"
            if agg["avg_latency_ms"] is not None
            else "manual"
        )
        pass_rate = agg.get("pass_rate")
        pass_str = f"{pass_rate * 100:.1f}%" if pass_rate is not None else "n/a"
        lines.append(
            f"| `{strat}` | "
            f"{agg['avg_input_tokens']:.0f} | "
            f"{agg['avg_output_tokens']:.0f} | "
            f"{agg['avg_snr'] * 100:.1f}% | "
            f"{agg['avg_adherence'] * 100:.1f}% | "
            f"{agg['total_relapses']} | "
            f"{agg['avg_anchor_accuracy'] * 100:.1f}% | "
            f"{agg.get('code_rate', 0.0) * 100:.1f}% | "
            f"{agg.get('delta_rate', 0.0) * 100:.1f}% | "
            f"{pass_str} | "
            f"{lat_str} |"
        )

    # ASCII Visualization
    max_tok = max(
        (float(aggregates[s]["avg_input_tokens"]) for s in STRATEGIES if s in aggregates),
        default=1.0,
    )
    lines.extend(
        [
            "",
            "## 2. ASCII Comparison (Token Footprint & Quality)",
            "",
            "```text",
            "Input Token Footprint (lower is cheaper):",
        ]
    )
    for strat in STRATEGIES:
        if strat not in aggregates:
            continue
        tok = float(aggregates[strat]["avg_input_tokens"])
        snr = float(aggregates[strat]["avg_snr"]) * 100.0
        adh = float(aggregates[strat]["avg_adherence"]) * 100.0
        rel = int(aggregates[strat]["total_relapses"])
        code_pct = float(aggregates[strat].get("code_rate", 0.0)) * 100.0
        delta_pct = float(aggregates[strat].get("delta_rate", 0.0)) * 100.0
        pass_rate = aggregates[strat].get("pass_rate")
        pass_str = f"{pass_rate * 100:>5.1f}%" if pass_rate is not None else "  n/a "
        lines.append(
            f"{strat:<20} | {_ascii_bar(tok, max_tok)} {tok:>6.0f} tok | "
            f"SNR {snr:>5.1f}% | Adh {adh:>5.1f}% | Relapses {rel} | "
            f"Code {code_pct:>5.1f}% | Delta {delta_pct:>5.1f}% | Pass@1 {pass_str}"
        )
    lines.append("```")

    # Per-Task Breakdown
    lines.extend(
        [
            "",
            "## 3. Per-Task Breakdown",
            "",
            "| Task | Strategy | Answered | Code | Delta | Pass@1 | Input Tok | Output Tok | Adherence | Relapses | Anchor Acc |",
            "|---|---|---|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for sc in scores:
        pass_cell = (
            "PASS"
            if sc.exec_passed is True
            else ("FAIL" if sc.exec_passed is False else "n/a")
        )
        lines.append(
            f"| `{sc.task_id}` | `{sc.strategy}` | "
            f"{'yes' if sc.has_response else 'no'} | "
            f"{'yes' if sc.has_code else 'no'} | "
            f"{'yes' if sc.has_valid_delta else 'no'} | "
            f"{pass_cell} | "
            f"{sc.input_tokens} | {sc.output_tokens} | "
            f"{sc.adherence_score * 100:.1f}% | {sc.relapse_count} | "
            f"{sc.anchor_accuracy * 100:.1f}% |"
        )

    # Detailed Violations & Relapses
    findings: list[str] = []
    for sc in scores:
        for v in sc.violations:
            findings.append(f"- Violation [{sc.task_id}/{sc.strategy}]: {v}")
        for r in sc.relapses:
            findings.append(f"- Relapse [{sc.task_id}/{sc.strategy}]: {r}")
        for h in sc.hallucinated_refs:
            findings.append(
                f"- Hallucinated Anchor [{sc.task_id}/{sc.strategy}]: {h}"
            )
    if findings:
        lines.extend(["", "## 4. Detected Violations, Relapses & Hallucinations", "", *findings])

    exec_scores = [sc for sc in scores if sc.exec_passed is not None]
    if exec_scores:
        ctx_exec = [sc for sc in exec_scores if sc.strategy == "ctxforge_compiled"]
        overall_passed = (
            all(sc.exec_passed for sc in ctx_exec)
            if ctx_exec
            else all(sc.exec_passed for sc in exec_scores)
        )
        lines.extend(
            [
                "",
                "## 5. Executable Verification (Isolated Sandbox Pass@1)",
                "",
                f"- Test command status: {'PASSED' if overall_passed else 'FAILED'}",
            ]
        )
        for strat in STRATEGIES:
            agg = aggregates.get(strat)
            if agg and agg.get("pass_rate") is not None:
                lines.append(
                    f"- `{strat}` Pass@1: {agg['pass_rate'] * 100:.1f}% "
                    f"({agg['exec_passed_count']}/{agg['exec_total_count']})"
                )
        for sc in exec_scores:
            status_label = "PASSED" if sc.exec_passed else "FAILED"
            excerpt = f" — `{sc.exec_output.splitlines()[-1]}`" if sc.exec_output else ""
            lines.append(f"  - `[{sc.task_id}/{sc.strategy}]`: {status_label}{excerpt}")

    # Hypotheses H1-H3 Conclusions
    full_agg = aggregates.get("baseline_full_dump", {})
    chat_agg = aggregates.get("baseline_long_chat", {})
    ctx_agg = aggregates.get("ctxforge_compiled", {})
    lines.extend(["", "## 6. Experimental Conclusions (Hypotheses H1-H3)", ""])

    if ctx_agg and full_agg:
        ctx_tok = float(ctx_agg["avg_input_tokens"])
        full_tok = float(full_agg["avg_input_tokens"])
        chat_tok = float(chat_agg.get("avg_input_tokens", 0.0))
        ctx_snr = float(ctx_agg["avg_snr"])
        full_snr = float(full_agg["avg_snr"])
        tok_reduction = ((1.0 - (ctx_tok / full_tok)) * 100.0) if full_tok > 0 else 0.0
        h1_ok = ctx_tok < full_tok and ctx_snr >= full_snr
        lines.append(
            f"- H1 (Token Footprint & Signal-to-Noise): "
            f"{'CONFIRMED' if h1_ok else 'INCONCLUSIVE'} — `ctxforge_compiled` uses "
            f"{ctx_tok:.0f} avg input tokens vs {full_tok:.0f} (`baseline_full_dump`, "
            f"{tok_reduction:.1f}% reduction) and {chat_tok:.0f} (`baseline_long_chat`), "
            f"with SNR {ctx_snr * 100:.1f}% vs {full_snr * 100:.1f}%."
        )
    if ctx_agg and chat_agg:
        ctx_rel = int(ctx_agg["total_relapses"])
        chat_rel = int(chat_agg["total_relapses"])
        ctx_adh = float(ctx_agg["avg_adherence"])
        chat_adh = float(chat_agg["avg_adherence"])
        answered_both = (
            int(ctx_agg["answered_count"]) > 0 and int(chat_agg["answered_count"]) > 0
        )
        ctx_pass = ctx_agg.get("pass_rate")
        chat_pass = chat_agg.get("pass_rate")
        pass_clause = ""
        pass_ok = True
        if ctx_pass is not None and chat_pass is not None:
            pass_clause = f", Pass@1 {ctx_pass * 100:.1f}% vs {chat_pass * 100:.1f}%"
            pass_ok = float(ctx_pass) >= float(chat_pass)
        h2_ok = answered_both and (ctx_rel <= chat_rel and ctx_adh >= chat_adh and pass_ok)
        lines.append(
            f"- H2 (Truth Governance & Relapse Prevention): "
            f"{'CONFIRMED' if h2_ok else ('PENDING RESPONSES' if not answered_both else 'INCONCLUSIVE')} — "
            f"`ctxforge_compiled` recorded {ctx_rel} relapses ({ctx_adh * 100:.1f}% adherence{pass_clause}) "
            f"vs {chat_rel} relapses ({chat_adh * 100:.1f}% adherence) in `baseline_long_chat`."
        )
    if ctx_agg:
        ctx_acc = float(ctx_agg["avg_anchor_accuracy"])
        chat_acc = float(chat_agg.get("avg_anchor_accuracy", 0.0))
        answered_ctx = int(ctx_agg["answered_count"]) > 0
        ctx_pass = ctx_agg.get("pass_rate")
        chat_pass = chat_agg.get("pass_rate")
        if ctx_pass is not None:
            chat_pass_val = float(chat_pass) if chat_pass is not None else 0.0
            h3_ok = answered_ctx and ctx_acc >= chat_acc and float(ctx_pass) >= chat_pass_val and float(ctx_pass) > 0.0
            pass_text = f" and {float(ctx_pass) * 100:.1f}% Pass@1 (vs {chat_pass_val * 100:.1f}%)"
        else:
            h3_ok = answered_ctx and ctx_acc >= chat_acc
            pass_text = ""
        lines.append(
            f"- H3 (Grounding & Anchor Accuracy): "
            f"{'CONFIRMED' if h3_ok else ('PENDING RESPONSES' if not answered_ctx else 'INCONCLUSIVE')} — "
            f"`ctxforge_compiled` achieved {ctx_acc * 100:.1f}% anchor accuracy{pass_text} "
            f"vs {chat_acc * 100:.1f}% for `baseline_long_chat`."
        )

    return "\n".join(line for line in lines if line is not None).rstrip() + "\n"

