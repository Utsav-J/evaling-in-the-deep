import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase

from src.composite_metric.metric import CompositeMetric

LOGS_DIR = Path(__file__).parent / "run_logs"
LOGS_DIR.mkdir(exist_ok=True)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY environment variable is not set. "
        "Set it before running: export GEMINI_API_KEY='your-key-here'"
    )

judge_model = GeminiModel(
    model="gemini-2.5-flash",
    api_key=GEMINI_API_KEY,
    temperature=0,
)

# ── Sample test data ───────────────────────────────────────────────────────
query = "What are the benefits of regular exercise?"

response = (
    "Regular exercise improves cardiovascular health, strengthens muscles, "
    "boosts mental health by reducing anxiety and depression, helps maintain "
    "a healthy weight, and improves sleep quality. It also enhances cognitive "
    "function and can increase lifespan."
)

context = [
    "Regular physical exercise has been shown to improve cardiovascular health "
    "by strengthening the heart and improving circulation.",
    "Exercise helps in maintaining a healthy body weight and reducing the risk "
    "of chronic diseases such as diabetes and obesity.",
    "Studies indicate that physical activity boosts mental health by reducing "
    "symptoms of anxiety and depression, and improving overall mood.",
    "Consistent exercise improves sleep quality and duration, contributing to "
    "better overall well-being.",
    "Research suggests that regular exercise can enhance cognitive function and "
    "may help in increasing overall lifespan.",
]

test_case = LLMTestCase(
    input=query,
    actual_output=response,
    context=context,
    retrieval_context=context,
)

composite_metric = CompositeMetric(model=judge_model, threshold=0.5)


def build_run_log(elapsed_seconds: float, metric: CompositeMetric, tc: LLMTestCase) -> dict:
    return {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": "composite_single_call",
        "elapsed_seconds": round(elapsed_seconds, 3),
        "test_case": {
            "input": tc.input,
            "actual_output": tc.actual_output,
            "context": tc.context,
            "retrieval_context": tc.retrieval_context,
        },
        "composite_score": metric.score,
        "sub_scores": metric.sub_scores,
        "success": metric.success,
    }


def save_run_log(log: dict) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{ts}_composite.json"
    path = LOGS_DIR / filename
    path.write_text(json.dumps(log, indent=2, default=str), encoding="utf-8")
    return path


def print_results(metric: CompositeMetric) -> None:
    print(f"\n{'-' * 60}")
    print(f"  Composite Score : {metric.score:.4f}")
    print(f"  Passed          : {metric.success}")
    print(f"  Sub-scores:")
    for name, val in metric.sub_scores.items():
        print(f"    {name:20s}: {val:.4f}")
    print(f"{'-' * 60}\n")


async def main():
    print("Running CompositeMetric (single LLM call)...")
    t0 = time.perf_counter()
    await composite_metric.a_measure(test_case)
    elapsed = time.perf_counter() - t0

    print_results(composite_metric)
    print(f"Wall-clock time: {elapsed:.2f}s")

    log = build_run_log(elapsed, composite_metric, test_case)
    path = save_run_log(log)
    print(f"Log saved -> {path}")


if __name__ == "__main__":
    asyncio.run(main())
