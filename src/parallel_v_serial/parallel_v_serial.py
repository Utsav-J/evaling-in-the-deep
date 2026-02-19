import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
)
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase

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

# ── Sample test data (swap these out for real data later) ──────────────────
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

# ── Metrics ────────────────────────────────────────────────────────────────
hallucination_metric = HallucinationMetric(
    model=judge_model,
    threshold=0.5,
    async_mode=True,
    include_reason=False,
)

answer_relevancy_metric = AnswerRelevancyMetric(
    model=judge_model,
    threshold=0.5,
    async_mode=True,
    include_reason=False,
)

faithfulness_metric = FaithfulnessMetric(
    model=judge_model,
    threshold=0.5,
    async_mode=True,
    include_reason=False,
    truths_extraction_limit=5,
)


async def run_metrics_parallel(
    test_case: LLMTestCase,
    metrics: list,
) -> list[tuple[str, float, str | None]]:
    """Run all metrics concurrently via their async a_measure method."""
    tasks = [metric.a_measure(test_case) for metric in metrics]
    await asyncio.gather(*tasks)
    return [(m.__class__.__name__, m.score, m.reason) for m in metrics]


async def run_metrics_serial(
    test_case: LLMTestCase,
    metrics: list,
) -> list[tuple[str, float, str | None]]:
    """Run all metrics one-by-one for comparison."""
    for metric in metrics:
        await metric.a_measure(test_case)
    return [(m.__class__.__name__, m.score, m.reason) for m in metrics]


def build_run_log(
    mode: str,
    results: list[tuple[str, float, str | None]],
    elapsed_seconds: float,
    tc: LLMTestCase,
) -> dict:
    return {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "test_case": {
            "input": tc.input,
            "actual_output": tc.actual_output,
            "context": tc.context,
            "retrieval_context": tc.retrieval_context,
        },
        "metrics": [
            {"name": name, "score": score, "reason": reason}
            for name, score, reason in results
        ],
    }


def save_run_log(log: dict) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{ts}_{log['mode']}.json"
    path = LOGS_DIR / filename
    path.write_text(json.dumps(log, indent=2, default=str), encoding="utf-8")
    return path


def print_results(results: list[tuple[str, float, str | None]]) -> None:
    for name, score, reason in results:
        print(f"\n{'─' * 60}")
        print(f"  Metric : {name}")
        print(f"  Score  : {score}")
        if reason:
            print(f"  Reason : {reason}")
    print(f"{'─' * 60}\n")


async def main():
    metrics = [hallucination_metric, answer_relevancy_metric, faithfulness_metric]

    # ── Parallel run ───────────────────────────────────────────────────────
    print("Running 3 metrics in PARALLEL...")
    t0 = time.perf_counter()
    parallel_results = await run_metrics_parallel(test_case, metrics)
    parallel_time = time.perf_counter() - t0
    print_results(parallel_results)
    print(f"Parallel wall-clock time: {parallel_time:.2f}s")

    parallel_log = build_run_log("parallel", parallel_results, parallel_time, test_case)
    p_path = save_run_log(parallel_log)
    print(f"Log saved → {p_path}")

    # ── Serial run (for comparison) ────────────────────────────────────────
    print("\nRunning 3 metrics SERIALLY (for comparison)...")
    t0 = time.perf_counter()
    serial_results = await run_metrics_serial(test_case, metrics)
    serial_time = time.perf_counter() - t0
    print_results(serial_results)
    print(f"Serial wall-clock time : {serial_time:.2f}s")

    serial_log = build_run_log("serial", serial_results, serial_time, test_case)
    s_path = save_run_log(serial_log)
    print(f"Log saved → {s_path}")

    # ── Summary ────────────────────────────────────────────────────────────
    if serial_time > 0:
        speedup = serial_time / parallel_time
        print(f"\nSpeedup: {speedup:.2f}x faster with parallel execution")


if __name__ == "__main__":
    asyncio.run(main())

