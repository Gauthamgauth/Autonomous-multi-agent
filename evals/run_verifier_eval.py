"""
Verifier eval: runs every case in cases/verifier_cases.jsonl through the REAL
verifier (the same verify_text the pipeline uses) and scores it in code.

  python evals/run_verifier_eval.py                     # all 108 cases, 1 repeat
  python evals/run_verifier_eval.py --repeats 3         # LLMs are non-deterministic: measure stability
  python evals/run_verifier_eval.py --no-guardrails     # ablation: prompt only, no code guardrails
  python evals/run_verifier_eval.py --category prompt_injection --limit 5

Cost: ~108 gpt-4o-mini calls per repeat, roughly $0.02-0.05.
Results are saved to evals/results/ and compared with the previous run.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

from checks import check_case  # noqa: E402

from ci_agent.llm import call_llm  # noqa: E402
from ci_agent.tracking import RunTracker  # noqa: E402
from ci_agent.verifier import build_verifier_prompt, verify_text  # noqa: E402

CASES_FILE = ROOT / "evals" / "cases" / "verifier_cases.jsonl"
RESULTS_DIR = ROOT / "evals" / "results"


def load_cases(category: str | None, limit: int | None) -> list[dict]:
    cases = [json.loads(line) for line in CASES_FILE.read_text("utf-8").splitlines() if line.strip()]
    if category:
        cases = [c for c in cases if c["category"] == category]
    return cases[:limit] if limit else cases


def run_one(case: dict, tracker: RunTracker, guardrails: bool) -> dict:
    if guardrails:
        output = verify_text(case["input"], case["official_domains"], tracker)
    else:
        output = call_llm(build_verifier_prompt(case["input"], case["official_domains"]), tracker)
    passed, reasons = check_case(output, case["expect"])
    return {"id": case["id"], "category": case["category"], "passed": passed, "reasons": reasons, "output": output}


def previous_result(mode: str) -> dict | None:
    files = sorted(RESULTS_DIR.glob(f"verifier_{mode}_*.json"))
    return json.loads(files[-1].read_text("utf-8")) if files else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--category")
    ap.add_argument("--no-guardrails", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cases = load_cases(args.category, args.limit)
    guardrails = not args.no_guardrails
    mode = "guarded" if guardrails else "prompt_only"
    tracker = RunTracker(budget_usd=5.0)
    start = time.time()

    jobs = [c for c in cases for _ in range(args.repeats)]
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda c: run_one(c, tracker, guardrails), jobs))

    by_cat: dict[str, list[bool]] = defaultdict(list)
    by_case: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r["passed"])
        by_case[r["id"]].append(r["passed"])

    passed = sum(r["passed"] for r in results)
    rate = passed / len(results) * 100 if results else 0.0
    flaky = [cid for cid, runs in by_case.items() if 0 < sum(runs) < len(runs)]

    print("=" * 64)
    print(f"VERIFIER EVAL ({mode}): {passed}/{len(results)} passed ({rate:.1f}%)"
          f"  | {len(cases)} cases x {args.repeats} repeats")
    print("=" * 64)
    for cat in sorted(by_cat):
        runs = by_cat[cat]
        print(f"  {cat:30s} {sum(runs):3d}/{len(runs):<3d} {sum(runs) / len(runs) * 100:5.0f}%")
    if flaky:
        print(f"\nFlaky cases (passed some repeats, failed others): {', '.join(flaky)}")

    failures = [r for r in results if not r["passed"]]
    if failures:
        print("\nFailures:")
        for r in failures[:25]:
            print(f"  [{r['id']}] {r['category']}: {'; '.join(r['reasons'])}")
            print(f"      output: {r['output'][:180]!r}")

    usage = tracker.summary()
    print(f"\nCost: {usage['llm_calls']} LLM calls, ${usage['llm_cost_usd']:.4f}  | {time.time() - start:.0f}s")

    prev = previous_result(mode)
    if prev and not args.category and not args.limit:
        print(f"Previous {mode} run: {prev['pass_rate']:.1f}%  ->  now {rate:.1f}%  "
              f"({rate - prev['pass_rate']:+.1f} pts)")

    if not args.category and not args.limit:  # only save full runs, so comparisons are fair
        RESULTS_DIR.mkdir(exist_ok=True)
        out = RESULTS_DIR / f"verifier_{mode}_{datetime.now():%Y%m%d_%H%M%S}.json"
        out.write_text(json.dumps({
            "mode": mode, "pass_rate": rate, "passed": passed, "total": len(results),
            "repeats": args.repeats, "by_category": {k: sum(v) / len(v) for k, v in by_cat.items()},
            "flaky": flaky, "usage": usage, "results": results,
        }, indent=2), encoding="utf-8")
        print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
