import os
import time

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")  # turn off usage tracking

from deepeval.models import DeepEvalBaseLLM

from app.rag.llm import call_gemini


class GeminiJudge(DeepEvalBaseLLM):
    """Lets DeepEval use Gemini (through our existing helper) as its judge."""

    RETRIES = 4

    def load_model(self):
        return None  # nothing to load, we call Gemini through call_gemini

    def generate(self, prompt: str) -> str:
        for attempt in range(self.RETRIES):
            try:
                return call_gemini(prompt)
            except RuntimeError:
                raise  # for example a missing API key, retrying won't help
            except Exception:
                if attempt == self.RETRIES - 1:
                    raise
                time.sleep(10 * (attempt + 1))  # wait, then retry (rate limits)

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return "Gemini judge"