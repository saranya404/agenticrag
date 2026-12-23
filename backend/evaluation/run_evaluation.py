import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase

from app.agent.graph import run_agent
from evaluation.judge import GeminiJudge

EVAL_DIR = Path(__file__).resolve().parent
GOLDEN_PATH = EVAL_DIR / "golden_dataset.json"
RESULTS_PATH = EVAL_DIR / "results" / "latest.json"
THRESHOLD = 0.5
METRIC_KEYS = ["answer_relevancy", "faithfulness", "contextual_precision", "contextual_recall"]


def load_golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def build_metrics(threshold: float = THRESHOLD) -> dict:
    options = {
        "model": GeminiJudge(),
        "threshold": threshold,
        "include_reason": True,
        "async_mode": False,   # one call at a time, avoids rate-limit bursts
    }
    return {
        "answer_relevancy": AnswerRelevancyMetric(**options),
        "faithfulness": FaithfulnessMetric(**options),
        "contextual_precision": ContextualPrecisionMetric(**options),
        "contextual_recall": ContextualRecallMetric(**options),
    }


def build_test_case(case: dict, document_name: str) -> LLMTestCase:
    """Run the real RAG agent and package its output for DeepEval."""
    result = run_agent(case["question"], [document_name])
    return LLMTestCase(
        input=case["question"],
        actual_output=result["answer"],
        expected_output=case["expected_answer"],
        retrieval_context=result["retrieved_context"],
        context=[case["reference_context"]],
    )


def evaluate_case(case: dict, document_name: str) -> dict:
    test_case = build_test_case(case, document_name)

    scores = {}
    for key, metric in build_metrics().items():
        try:
            metric.measure(test_case)
            scores[key] = {
                "score": round(metric.score, 3),
                "passed": metric.is_successful(),
                "reason": metric.reason,
            }
        except Exception as error:   # one failing metric must not stop the whole run
            scores[key] = {"score": None, "passed": False, "reason": f"Error: {error}"}

    return {
        "question": case["question"],
        "expected_answer": case["expected_answer"],
        "actual_answer": test_case.actual_output,
        "retrieved_chunks": len(test_case.retrieval_context or []),
        "metrics": scores,
    }


def summarize(case_results: list[dict]) -> dict:
    averages = {}
    for key in METRIC_KEYS:
        scores = [c["metrics"][key]["score"] for c in case_results
                  if c["metrics"][key]["score"] is not None]
        averages[key] = round(sum(scores) / len(scores), 3) if scores else None

    all_passed = sum(1 for c in case_results if all(m["passed"] for m in c["metrics"].values()))
    return {
        "average_scores": averages,
        "total_cases": len(case_results),
        "cases_all_passed": all_passed,
    }


def run_evaluation(limit: int | None = None) -> dict:
    dataset = load_golden()
    cases = dataset["test_cases"][:limit] if limit else dataset["test_cases"]

    results = []
    for number, case in enumerate(cases, start=1):
        print(f"[{number}/{len(cases)}] {case['question']}")
        results.append(evaluate_case(case, dataset["document_name"]))

    report = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "document_name": dataset["document_name"],
        "threshold": THRESHOLD,
        "summary": summarize(results),
        "cases": results,
    }
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    report = run_evaluation(limit)
    print("\nSUMMARY")
    print(json.dumps(report["summary"], indent=2))
    print(f"\nFull report saved to {RESULTS_PATH}")