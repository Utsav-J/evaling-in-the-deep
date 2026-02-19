"""
CompositeMetric — Hallucination + Answer Relevancy + Faithfulness in ONE LLM call.

Instead of running 3 separate DeepEval metrics (each making multiple LLM round-trips),
this metric sends a single, carefully structured prompt to the judge LLM and parses back
all three scores from the JSON response.
"""

from __future__ import annotations

import json
import os
import re

from deepeval.metrics import BaseMetric
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase


EVALUATION_PROMPT = """\
You are a strict evaluation judge. You will be given:
- **Query**: The user's original question.
- **Answer**: The LLM-generated response to the query.
- **Context**: A list of ground-truth reference passages.

Evaluate the Answer on the three dimensions below. For each dimension, give a score
from 0.0 to 1.0 (two decimal places) where 1.0 is perfect.

### Dimensions

1. **hallucination** (0 = no hallucination, 1 = fully hallucinated)
   For every context passage, check whether the Answer *contradicts* it.
   Score = (number of contradicted passages) / (total passages).
   A lower score means less hallucination.

2. **answer_relevancy** (0 = irrelevant, 1 = fully relevant)
   Break the Answer into individual statements.
   Score = (statements relevant to the Query) / (total statements).

3. **faithfulness** (0 = unfaithful, 1 = fully faithful)
   Extract factual claims from the Answer.
   Score = (claims supported by the Context) / (total claims).

### Input

**Query**: {query}

**Answer**: {answer}

**Context**:
{context}

### Output format

Return ONLY a JSON object — no markdown fences, no commentary:
{{"hallucination": <float>, "answer_relevancy": <float>, "faithfulness": <float>}}
"""


def _build_judge(
    model_name: str = "gemini-2.5-flash",
    api_key: str | None = None,
) -> GeminiModel:
    key = api_key or os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise RuntimeError(
            "No Gemini API key provided. Pass api_key= or set GEMINI_API_KEY."
        )
    return GeminiModel(model=model_name, api_key=key, temperature=0)


def _format_context(context: list[str]) -> str:
    return "\n".join(f"  [{i + 1}] {c}" for i, c in enumerate(context))


_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def _parse_scores(text: str) -> dict[str, float]:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]

    m = _JSON_RE.search(text)
    if not m:
        raise ValueError(f"Could not find JSON object in LLM response:\n{text}")

    raw = json.loads(m.group())
    required = {"hallucination", "answer_relevancy", "faithfulness"}
    missing = required - raw.keys()
    if missing:
        raise ValueError(f"Missing keys in LLM response: {missing}")
    return {k: float(raw[k]) for k in required}


class CompositeMetric(BaseMetric):
    """Evaluates hallucination, answer relevancy, and faithfulness in one LLM call."""

    def __init__(
        self,
        threshold: float = 0.5,
        model: GeminiModel | None = None,
        model_name: str = "gemini-2.5-flash",
        api_key: str | None = None,
        strict_mode: bool = False,
    ):
        self.threshold = 1.0 if strict_mode else threshold
        self.strict_mode = strict_mode
        self.include_reason = False
        self.async_mode = True

        self._model = model or _build_judge(model_name, api_key)

        self.sub_scores: dict[str, float] = {}

    # ── Core evaluation ──────────────────────────────────────────────────
    def _build_prompt(self, test_case: LLMTestCase) -> str:
        ctx = test_case.context or test_case.retrieval_context or []
        return EVALUATION_PROMPT.format(
            query=test_case.input,
            answer=test_case.actual_output,
            context=_format_context(ctx),
        )

    def _compute(self, llm_output: str) -> float:
        self.sub_scores = _parse_scores(llm_output)

        composite = (
            (1 - self.sub_scores["hallucination"])
            + self.sub_scores["answer_relevancy"]
            + self.sub_scores["faithfulness"]
        ) / 3

        self.score = 0.0 if self.strict_mode and composite < self.threshold else composite
        self.reason = None
        self.success = self.score >= self.threshold
        return self.score

    def measure(self, test_case: LLMTestCase) -> float:
        try:
            prompt = self._build_prompt(test_case)
            llm_output, _cost = self._model.generate(prompt)
            return self._compute(llm_output)
        except Exception as e:
            self.error = str(e)
            raise

    async def a_measure(self, test_case: LLMTestCase) -> float:
        try:
            prompt = self._build_prompt(test_case)
            llm_output, _cost = await self._model.a_generate(prompt)
            return self._compute(llm_output)
        except Exception as e:
            self.error = str(e)
            raise

    # ── BaseMetric plumbing ──────────────────────────────────────────────
    def is_successful(self) -> bool:
        if self.error is not None:
            self.success = False
        else:
            try:
                self.success = self.score >= self.threshold
            except TypeError:
                self.success = False
        return self.success

    @property
    def __name__(self):
        return "Composite Metric (Hallucination + Relevancy + Faithfulness)"
