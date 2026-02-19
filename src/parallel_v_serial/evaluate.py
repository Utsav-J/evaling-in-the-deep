"""
Lightweight parallel evaluation of DeepEval metrics.

Usage:
    from evaluate import parallel_evaluate

    results = await parallel_evaluate(
        input="What is X?",
        actual_output="X is ...",
        context=["X is defined as ..."],
        retrieval_context=["X is defined as ..."],
    )
    # results -> [{"metric": "HallucinationMetric", "score": 0.0}, ...]

Or synchronously:
    results = parallel_evaluate_sync(...)
"""

import asyncio
import os

from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
)
from deepeval.metrics import BaseMetric
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase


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


def _default_metrics(judge: GeminiModel) -> list[BaseMetric]:
    return [
        HallucinationMetric(
            model=judge, threshold=0.5, async_mode=True, include_reason=False,
        ),
        AnswerRelevancyMetric(
            model=judge, threshold=0.5, async_mode=True, include_reason=False,
        ),
        FaithfulnessMetric(
            model=judge, threshold=0.5, async_mode=True, include_reason=False,
            truths_extraction_limit=5,
        ),
    ]


async def parallel_evaluate(
    input: str,
    actual_output: str,
    context: list[str] | None = None,
    retrieval_context: list[str] | None = None,
    *,
    metrics: list[BaseMetric] | None = None,
    model_name: str = "gemini-2.5-flash",
    api_key: str | None = None,
) -> list[dict]:
    """
    Run metrics in parallel and return a list of score dicts.

    Pass your own `metrics` list to override the defaults, or just supply the
    test-case fields and let the function build everything for you.
    """
    if metrics is None:
        judge = _build_judge(model_name, api_key)
        metrics = _default_metrics(judge)

    test_case = LLMTestCase(
        input=input,
        actual_output=actual_output,
        context=context,
        retrieval_context=retrieval_context,
    )

    await asyncio.gather(*(m.a_measure(test_case) for m in metrics))

    return [
        {"metric": m.__class__.__name__, "score": m.score, "reason": m.reason}
        for m in metrics
    ]


def parallel_evaluate_sync(
    input: str,
    actual_output: str,
    context: list[str] | None = None,
    retrieval_context: list[str] | None = None,
    **kwargs,
) -> list[dict]:
    """Synchronous wrapper around parallel_evaluate for non-async callers."""
    return asyncio.run(
        parallel_evaluate(
            input=input,
            actual_output=actual_output,
            context=context,
            retrieval_context=retrieval_context,
            **kwargs,
        )
    )
