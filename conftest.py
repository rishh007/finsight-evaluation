"""
conftest.py — saves DeepEval metric results locally as JSON after every test run.
Output: eval_results.json (same directory as this file)

Usage: just place this file next to test_finsight_evaluation.py — pytest picks it up automatically.
"""

import json
import time
import pytest
from pathlib import Path
from deepeval.test_case import LLMTestCase
from deepeval import assert_test


# ── Storage for results across the session ────────────────────────────────────
_results: list[dict] = []


# ── Patch assert_test to intercept every metric evaluation ───────────────────
_original_assert_test = assert_test

def _capturing_assert_test(test_case: LLMTestCase, metrics: list, *args, **kwargs):
    """Wraps assert_test to record metric scores before raising any assertion."""
    # Run the real evaluation first
    for metric in metrics:
        try:
            metric.measure(test_case)
        except Exception:
            pass  # still want to record even if measure crashes

    # Record scores
    record = {
        "input":        test_case.input,
        "actual_output": test_case.actual_output,
        "timestamp":    time.strftime("%Y-%m-%dT%H:%M:%S"),
        "metrics":      {}
    }
    for metric in metrics:
        record["metrics"][metric.__class__.__name__] = {
            "score":     getattr(metric, "score", None),
            "threshold": getattr(metric, "threshold", None),
            "passed":    getattr(metric, "score", 0) >= getattr(metric, "threshold", 1),
            "reason":    getattr(metric, "reason", None),
        }

    _results.append(record)

    # Now run the real assert (raises AssertionError if failed)
    _original_assert_test(test_case, metrics, *args, **kwargs)


# Monkey-patch at module level so all test classes use the capturing version
import deepeval as _deepeval
_deepeval.assert_test = _capturing_assert_test

# Also patch it in the test module's namespace after collection
def pytest_collection_finish(session):
    for item in session.items:
        module = item.module
        if hasattr(module, "assert_test"):
            module.assert_test = _capturing_assert_test


# ── Write results to JSON after session ends ──────────────────────────────────
def pytest_sessionfinish(session, exitstatus):
    if not _results:
        return

    output_path = Path(__file__).parent / "eval_results.json"

    summary = {
        "run_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_tests":   len(_results),
        "passed":        sum(
            1 for r in _results
            if all(m["passed"] for m in r["metrics"].values())
        ),
        "failed":        sum(
            1 for r in _results
            if any(not m["passed"] for m in r["metrics"].values())
        ),
        "results": _results,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n✅ DeepEval results saved → {output_path}")