# import json
# import os
# from pathlib import Path

# import pytest

# GOLDEN = Path(__file__).resolve().parents[1] / "evaluation" / "golden_dataset.json"
# DATA = json.loads(GOLDEN.read_text(encoding="utf-8")) if GOLDEN.exists() else {"document_name": "", "test_cases": []}

# pytestmark = pytest.mark.skipif(
#     os.getenv("RUN_EVALS") != "1",
#     reason="Set RUN_EVALS=1 to run DeepEval tests (they use many Gemini calls)",
# )


# @pytest.mark.parametrize("case", DATA["test_cases"], ids=lambda c: c["question"][:40])
# def test_rag_quality(case):
#     from deepeval import assert_test
#     from evaluation.run_evaluation import build_metrics, build_test_case

#     test_case = build_test_case(case, DATA["document_name"])
#     assert_test(test_case, list(build_metrics().values()))