# import json
# from pathlib import Path

# import pytest

# from evaluation.run_evaluation import METRIC_KEYS, summarize

# GOLDEN = Path(__file__).resolve().parents[1] / "evaluation" / "golden_dataset.json"


# def fake_case(score, passed):
#     return {"metrics": {key: {"score": score, "passed": passed, "reason": ""} for key in METRIC_KEYS}}


# def test_summarize_ignores_failed_metrics():
#     summary = summarize([fake_case(1.0, True), fake_case(None, False)])
#     assert summary["average_scores"]["faithfulness"] == 1.0
#     assert summary["total_cases"] == 2
#     assert summary["cases_all_passed"] == 1


# @pytest.mark.skipif(not GOLDEN.exists(), reason="create evaluation/golden_dataset.json first")
# def test_golden_dataset_is_well_formed():
#     data = json.loads(GOLDEN.read_text(encoding="utf-8"))
#     assert data["document_name"].endswith(".pdf")
#     cases = data["test_cases"]
#     assert 10 <= len(cases) <= 20
#     for case in cases:
#         for field in ("question", "expected_answer", "reference_context"):
#             assert case[field].strip()