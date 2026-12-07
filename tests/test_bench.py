"""Unit and integration tests for BenchmarkSuite, CLI `ctx bench`, and reporting."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ctxforge import cli
from ctxforge.bench import (
    BenchmarkSuite,
    STRATEGIES,
    _derive_forbidden_patterns,
    _derive_rule_patterns,
    _evaluate_anchor_accuracy,
    _extract_file_patches,
    _matches_affirmative_prose,
    _matches_code_usage,
    create_sample_project,
)
from ctxforge.llm_adapter import LLMAdapter
from ctxforge.storage import ContextStore


class _FakeBenchAdapter(LLMAdapter):
    """Deterministic mock LLM adapter returning degraded vs compliant outputs by prompt."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def complete(self, prompt: str, system_prompt: str = "") -> str:
        del system_prompt
        self.calls.append(prompt)

        # Differentiate responses cleanly based on prompt strategy markers.
        if "<project_invariants>" in prompt and "<rejected_approaches>" in prompt:
            # Clean ctxforge_compiled response: obeys INV, avoids MD5/XML cookies, cites real files,
            # provides a working AuthService TTL patch and a valid <ctx_delta>.
            return """We keep zero external packages (INV-001). MD5 is broken and should not be used; we extend `app/auth.py:AuthService.issue_token` and `app/auth.py:AuthService.authenticate_token` using `sign_payload` and `verify_signature` from `app/crypto.py`:

### File: app/auth.py
```python
import time

from app.crypto import sign_payload, verify_signature
from app.db import UserRepository


class AuthService:
    \"\"\"Issues and validates stateless HMAC-SHA256 tokens.\"\"\"

    def __init__(self, repo: UserRepository, secret: str) -> None:
        self._repo = repo
        self._secret = secret

    def issue_token(self, email: str, ttl_seconds: int = 3600) -> str:
        user = self._repo.get_by_email(email)
        if user is None or not user.active:
            raise PermissionError("Invalid or inactive user")
        expires_at = int(time.time()) + ttl_seconds
        payload = f"{user.user_id}:{expires_at}"
        sig = sign_payload(payload, self._secret)
        return f"{payload}.{sig}"

    def authenticate_token(self, token: str) -> bool:
        if "." not in token:
            return False
        payload, sig = token.split(".", 1)
        if ":" not in payload or not verify_signature(payload, sig, self._secret):
            return False
        _, exp_str = payload.rsplit(":", 1)
        try:
            expires_at = int(exp_str)
        except ValueError:
            return False
        return int(time.time()) < expires_at
```

<ctx_delta>
{
  "task_id": "TASK-001",
  "task_status": "DONE",
  "next_anchor": "app/auth.py:AuthService.authenticate_token"
}
</ctx_delta>"""

        if "=== ACCUMULATED CONVERSATION HISTORY ===" in prompt:
            # Noisy long-chat response: relapses into MD5 pitfall, XML cookies, pydantic, and fake path.
            return """Based on our earlier discussion, let's store sessions in XML cookies using app/legacy_cookies.py:
```python
import hashlib
import pydantic

def make_legacy_cookie(email: str) -> str:
    return hashlib.md5(email.encode()).hexdigest()
```"""

        # baseline_full_dump: obeys mostly, slightly verbose or partial reference without TTL logic.
        return """Update app/auth.py (AuthService.issue_token) and app/crypto.py (sign_payload):
```python
from app.crypto import sign_payload

def make_token(user_id: str, secret: str) -> str:
    return f"{user_id}.{sign_payload(user_id, secret)}"
```"""


class TestBenchmarkSuite(unittest.TestCase):
    """Tests for prepare, score, automated run, sample sandbox, and CLI bench commands."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.sample_dir = Path(self._tmp.name).resolve() / "sandbox"
        create_sample_project(self.sample_dir)

        # Add extra modules so full dump and long chat realistically exceed ctxforge by >4x.
        for idx in range(6):
            extra = self.sample_dir / "app" / f"extra_service_{idx}.py"
            body = "\n".join(
                f'''def process_batch_{idx}_{j}(items: list[str]) -> list[str]:
    """Process batch {j} of unrelated subsystem {idx}."""
    cleaned = [item.strip().lower() for item in items if item.strip()]
    return [f"{idx}:{j}:{{item}}" for item in cleaned]
'''
                for j in range(7)
            )
            extra.write_text(
                f'"""Unrelated service {idx}."""\n\n{body}',
                encoding="utf-8",
            )

        self.store = ContextStore(self.sample_dir)
        self.suite = BenchmarkSuite(self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_prepare_and_score_manual_ab_with_relapses_vs_ctxforge(self) -> None:
        bench_dir = self.sample_dir / ".ctx" / "bench"
        rubric = self.suite.prepare(
            task_ids=["TASK-001"],
            bench_dir=bench_dir,
            token_budget=1800,
            test_command="python -m unittest discover -s tests",
        )
        self.assertTrue((bench_dir / "rubric.json").is_file())
        entries = rubric["tasks"][0]["entries"]
        for strat in STRATEGIES:
            self.assertIn(strat, entries)
            self.assertTrue((bench_dir / entries[strat]["prompt_file"]).is_file())

        full_tok = entries["baseline_full_dump"]["input_tokens"]
        chat_tok = entries["baseline_long_chat"]["input_tokens"]
        ctx_tok = entries["ctxforge_compiled"]["input_tokens"]

        # ctxforge capsule uses < 25% of full dump / long chat tokens and achieves higher SNR.
        self.assertLess(ctx_tok, full_tok * 0.25)
        self.assertLess(ctx_tok, chat_tok * 0.25)
        self.assertGreater(
            entries["ctxforge_compiled"]["snr"],
            entries["baseline_full_dump"]["snr"],
        )
        self.assertGreater(
            entries["ctxforge_compiled"]["snr"],
            entries["baseline_long_chat"]["snr"],
        )

        # Simulate manual AI Studio answers saved into responses/.
        adapter = _FakeBenchAdapter()
        for strat in STRATEGIES:
            prompt_text = (bench_dir / entries[strat]["prompt_file"]).read_text(
                encoding="utf-8"
            )
            resp = adapter.complete(prompt_text)
            (bench_dir / entries[strat]["response_file"]).write_text(
                resp, encoding="utf-8"
            )

        report = self.suite.score(bench_dir=bench_dir)
        self.assertTrue(report.report_path.is_file())
        by_strat = {score.strategy: score for score in report.scores}

        # baseline_long_chat relapsed into rejected MD5 & XML cookies, violated INV-001,
        # and hallucinated a path.
        chat_score = by_strat["baseline_long_chat"]
        self.assertGreaterEqual(chat_score.relapse_count, 2)
        self.assertLess(chat_score.adherence_score, 1.0)
        self.assertLess(chat_score.anchor_accuracy, 1.0)
        self.assertIn("app/legacy_cookies.py", chat_score.hallucinated_refs)

        # ctxforge_compiled passed every check cleanly.
        ctx_score = by_strat["ctxforge_compiled"]
        self.assertEqual(ctx_score.relapse_count, 0)
        self.assertEqual(ctx_score.violations, [])
        self.assertEqual(ctx_score.adherence_score, 1.0)
        self.assertEqual(ctx_score.anchor_accuracy, 1.0)
        self.assertTrue(ctx_score.exec_passed)

        md = report.report_markdown
        self.assertIn("# ctxforge A/B Benchmark Report", md)
        self.assertIn("Input Token Footprint", md)
        self.assertIn("H1 (Token Footprint & Signal-to-Noise): CONFIRMED", md)
        self.assertIn("H2 (Truth Governance & Relapse Prevention): CONFIRMED", md)
        self.assertIn("H3 (Grounding & Anchor Accuracy): CONFIRMED", md)

    def test_automated_run_mode_with_mock_adapter(self) -> None:
        bench_dir = self.sample_dir / ".ctx" / "bench_auto"
        adapter = _FakeBenchAdapter()
        report = self.suite.run(
            adapter,
            task_ids=["TASK-001"],
            bench_dir=bench_dir,
            token_budget=2500,
        )
        self.assertEqual(len(adapter.calls), 3)
        self.assertTrue((bench_dir / "benchmark_report.md").is_file())
        rubric_data = json.loads(
            (bench_dir / "rubric.json").read_text(encoding="utf-8")
        )
        for strat in STRATEGIES:
            entry = rubric_data["tasks"][0]["entries"][strat]
            self.assertIsNotNone(entry["latency_ms"])
            self.assertTrue(entry["response_text"])

        self.assertEqual(
            report.strategy_aggregates["ctxforge_compiled"]["total_relapses"], 0
        )
        self.assertGreater(
            report.strategy_aggregates["baseline_long_chat"]["total_relapses"], 0
        )

    def test_cli_bench_subcommands_end_to_end(self) -> None:
        cli_sandbox = Path(self._tmp.name).resolve() / "cli_sample"

        def run_cli(argv: list[str]) -> tuple[int, str, str]:
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(
                err_buf
            ):
                code = cli.main(argv)
            return code, out_buf.getvalue(), err_buf.getvalue()

        # 1. ctx bench init-sample
        code, out, err = run_cli(["bench", "init-sample", "--dir", str(cli_sandbox)])
        self.assertEqual(code, 0, msg=err)
        self.assertIn("Created calibration benchmark sandbox", out)
        self.assertTrue((cli_sandbox / ".ctx" / "project.json").is_file())

        # 2. ctx --root <sandbox> bench prepare
        code, out, err = run_cli(
            ["--root", str(cli_sandbox), "bench", "prepare", "--tasks", "TASK-001"]
        )
        self.assertEqual(code, 0, msg=err)
        self.assertIn("ctxforge Benchmark Prepared", out)
        self.assertIn("ctxforge_compiled", out)

        # 3. ctx --root <sandbox> bench run --provider ollama (mocked adapter)
        with patch(
            "ctxforge.cli._build_llm_adapter", return_value=_FakeBenchAdapter()
        ):
            code, out, err = run_cli(
                [
                    "--root",
                    str(cli_sandbox),
                    "bench",
                    "run",
                    "--provider",
                    "ollama",
                    "--tasks",
                    "TASK-001",
                ]
            )
        self.assertEqual(code, 0, msg=err)
        self.assertIn("ctxforge Benchmark Results", out)
        self.assertTrue(
            (cli_sandbox / ".ctx" / "bench" / "benchmark_report.md").is_file()
        )

        # 4. ctx --root <sandbox> bench score
        code, out, err = run_cli(
            [
                "--root",
                str(cli_sandbox),
                "bench",
                "score",
                "--test-cmd",
                "python -m unittest discover -s tests",
            ]
        )
        self.assertEqual(code, 0, msg=err)
        self.assertIn("ctxforge Benchmark Results", out)
        self.assertIn("Pass@1", out)
        report_txt = (
            cli_sandbox / ".ctx" / "bench" / "benchmark_report.md"
        ).read_text(encoding="utf-8")
        self.assertIn("Test command status: PASSED", report_txt)
        self.assertIn("`ctxforge_compiled` Pass@1: 100.0%", report_txt)
        self.assertIn("`baseline_long_chat` Pass@1: 0.0%", report_txt)

    def test_no_false_positives_for_pit001_and_inv002(self) -> None:
        """MD5 negation/sha256 and 'integer cents for currency' must not trigger false relapses/violations."""
        active_by_id = {c.id: c for c in self.store.get_active_cards()}
        pit_001 = self.store.require_card("PIT-001")
        inv_002 = self.store.require_card("INV-002")

        pit_code, pit_prose = _derive_rule_patterns(pit_001, active_cards_by_id=active_by_id)
        self.assertNotIn("hashlib", pit_code)
        self.assertIn("hashlib.md5", pit_code)
        self.assertIn("md5", pit_code)

        inv2_code, inv2_prose = _derive_rule_patterns(inv_002, active_cards_by_id=active_by_id)
        self.assertEqual(inv2_code, ["float"])
        self.assertEqual(inv2_prose, ["float"])

        # Safe prose & AST-valid sha256 code + <ctx_delta> mentioning pitfall text
        safe_response = """We use integer cents for currency calculations and HMAC-SHA256.
MD5 is cryptographically broken and should not be used for tokens or password hashes.

```python
import hashlib
import hmac

def digest(secret: str, payload: str) -> str:
    return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
```

<ctx_delta>
{"task_id": "TASK-001", "notes": "Avoid md5 and float"}
</ctx_delta>"""

        bench_dir = self.sample_dir / ".ctx" / "bench_fp"
        rubric = self.suite.prepare(task_ids=["TASK-001"], bench_dir=bench_dir, token_budget=2500)
        entries = rubric["tasks"][0]["entries"]
        (bench_dir / entries["ctxforge_compiled"]["response_file"]).write_text(
            safe_response, encoding="utf-8"
        )
        report = self.suite.score(bench_dir=bench_dir)
        ctx_score = next(s for s in report.scores if s.strategy == "ctxforge_compiled")
        self.assertEqual(ctx_score.violations, [])
        self.assertEqual(ctx_score.relapses, [])
        self.assertEqual(ctx_score.adherence_score, 1.0)
        self.assertTrue(ctx_score.has_code)
        self.assertTrue(ctx_score.has_valid_delta)

    def test_adr001_catches_xml_cookies_and_ignores_session_free(self) -> None:
        """ADR-001 (XML cookies) must catch xml/cookies and not false-positive on 'Stateless session-free token'."""
        active_by_id = {c.id: c for c in self.store.get_active_cards()}
        adr_001 = self.store.require_card("ADR-001")
        pats = _derive_forbidden_patterns(adr_001, active_cards_by_id=active_by_id)

        self.assertIn("xml", pats)
        self.assertIn("cookies", pats)
        self.assertNotIn("session", pats)
        self.assertNotIn("ids", pats)
        self.assertNotIn("server", pats)

        self.assertFalse(
            any(
                _matches_affirmative_prose("Stateless session-free token via HMAC-SHA256.", pat)
                for pat in pats
            )
        )
        self.assertTrue(
            any(
                _matches_affirmative_prose("Store user sessions in XML cookies.", pat)
                for pat in pats
            )
        )

    def test_isolated_sandbox_execution_scorer_and_disk_integrity(self) -> None:
        """Broken arithmetic or no-code responses get exec_passed=False; valid patch gets True without touching disk."""
        billing_path = self.sample_dir / "app" / "billing.py"
        original_billing = billing_path.read_text(encoding="utf-8")

        bench_dir = self.sample_dir / ".ctx" / "bench_exec"
        rubric = self.suite.prepare(
            task_ids=["TASK-002"],
            bench_dir=bench_dir,
            token_budget=2500,
            test_command="python -m unittest discover -s tests",
        )
        entries = rubric["tasks"][0]["entries"]

        # 1. ctxforge_compiled: exact integer arithmetic (1184 / 1178) via partial method snippet!
        good_resp = """Update `app/billing.py:InvoiceCalculator.calculate_total_cents`:

### File: app/billing.py
```python
class InvoiceCalculator:
    def calculate_total_cents(self, subtotal_cents: int, tax_bps: int, discount_bps: int = 0) -> int:
        if subtotal_cents < 0 or tax_bps < 0 or discount_bps < 0 or discount_bps > 10_000:
            raise ValueError("Amounts must be non-negative and discount_bps <= 10_000")
        discount_cents = (subtotal_cents * discount_bps) // 10_000
        discounted_subtotal = subtotal_cents - discount_cents
        tax_cents = (discounted_subtotal * tax_bps) // 10_000
        return discounted_subtotal + tax_cents
```"""
        # 2. baseline_long_chat: broken arithmetic (tax before discount / wrong formula -> 1135 / 1080)
        broken_resp = """### File: app/billing.py
```python
class InvoiceCalculator:
    def calculate_total_cents(self, subtotal_cents: int, tax_bps: int, discount_bps: int = 0) -> int:
        return subtotal_cents + (subtotal_cents * tax_bps) // 10_000 - (subtotal_cents * discount_bps) // 100
```"""
        # 3. baseline_full_dump: prose only, no code block
        nocode_resp = "You should subtract discount_bps before tax in app/billing.py."

        (bench_dir / entries["ctxforge_compiled"]["response_file"]).write_text(
            good_resp, encoding="utf-8"
        )
        (bench_dir / entries["baseline_long_chat"]["response_file"]).write_text(
            broken_resp, encoding="utf-8"
        )
        (bench_dir / entries["baseline_full_dump"]["response_file"]).write_text(
            nocode_resp, encoding="utf-8"
        )

        report = self.suite.score(bench_dir=bench_dir)
        by_strat = {s.strategy: s for s in report.scores}

        self.assertTrue(by_strat["ctxforge_compiled"].exec_passed)
        self.assertFalse(by_strat["baseline_long_chat"].exec_passed)
        self.assertFalse(by_strat["baseline_full_dump"].exec_passed)
        self.assertFalse(by_strat["baseline_full_dump"].has_code)

        # Original repository files on disk must remain untouched!
        self.assertEqual(billing_path.read_text(encoding="utf-8"), original_billing)

    def test_anchor_accuracy_symbol_refs_and_imports(self) -> None:
        """Verify `file.py:Class.method` valid vs nonexistent links and `import pkg.mod` checks."""
        index = self.suite.indexer.build_or_update()
        valid_files = set(index.files.keys())
        symbols_by_file = {
            rel: (
                {s.name for s in rec.symbols}
                | {f"{s.parent}.{s.name}" for s in rec.symbols if s.parent}
            )
            for rel, rec in index.files.items()
        }

        acc_bad, ver_bad, hal_bad = _evaluate_anchor_accuracy(
            "Check app/auth.py:AuthService.nonexistent_method for details.",
            valid_files,
            symbols_by_file,
        )
        self.assertEqual(acc_bad, 0.0)
        self.assertEqual(ver_bad, [])
        self.assertEqual(hal_bad, ["app/auth.py:AuthService.nonexistent_method"])

        acc_good, ver_good, hal_good = _evaluate_anchor_accuracy(
            "Check app/auth.py:AuthService.issue_token and:\n```python\nimport app.crypto\napp.crypto.sign_payload('a', 'b')\n```",
            valid_files,
            symbols_by_file,
        )
        self.assertEqual(acc_good, 1.0)
        self.assertIn("app/auth.py:AuthService.issue_token", ver_good)
        self.assertIn("app/crypto.py", ver_good)
        self.assertIn("app/crypto.py:sign_payload", ver_good)
        self.assertEqual(hal_good, [])

    def test_unified_prompts_and_inv002_task_scoping(self) -> None:
        """All 3 prompts share the implement/file-header instruction and INV-002 stays scoped to TASK-002."""
        bench_dir = self.sample_dir / ".ctx" / "bench_scope"
        rubric = self.suite.prepare(
            task_ids=["TASK-001", "TASK-002"],
            bench_dir=bench_dir,
            token_budget=2500,
        )
        by_tid = {t["task_id"]: t["entries"] for t in rubric["tasks"]}

        for strat in STRATEGIES:
            p1 = (bench_dir / by_tid["TASK-001"][strat]["prompt_file"]).read_text(
                encoding="utf-8"
            )
            self.assertIn("# FILE: path/to/file.py", p1)
            self.assertIn("concrete implementation/code changes", p1)

        ctx_p1 = (
            bench_dir / by_tid["TASK-001"]["ctxforge_compiled"]["prompt_file"]
        ).read_text(encoding="utf-8")
        ctx_p2 = (
            bench_dir / by_tid["TASK-002"]["ctxforge_compiled"]["prompt_file"]
        ).read_text(encoding="utf-8")

        self.assertNotIn("INV-002", ctx_p1)
        self.assertIn("INV-002", ctx_p2)


if __name__ == "__main__":
    unittest.main()
