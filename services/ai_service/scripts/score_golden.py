"""Golden-set score report (T3-4).

Run from services/ai_service:
    python scripts/score_golden.py mock groq

For each mode it prints: valid quizzes (newly generated), right answers (the model
answers the golden questions) and the average time per AI call. There is no backup
provider on purpose, so a failed call never gets another mode's score.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GOLDEN_PATH = ROOT / "tests" / "golden" / "quiz_golden.json"
TIMEOUT_SECONDS = 120


def score(mode: str) -> str:
    """Run the golden set through one mode and return its table row."""
    from app.generation.safety import check_safety
    from app.generation.validator import validate_payload
    from app.prompts import build_prompt
    from app.providers import get_primary
    from app.schemas import GenerationRequest

    provider = get_primary()
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    times, errors = [], []
    valid = quizzes = right = total = 0

    def call(prompt: str) -> dict:
        start = time.monotonic()
        data = provider.generate(prompt, "quiz", timeout=TIMEOUT_SECONDS)
        times.append(time.monotonic() - start)
        return data

    for skill, entry in golden["skills"].items():
        quizzes += 1
        request = GenerationRequest(task="quiz", skillKey=skill, level=entry["level"])
        try:
            check_safety(validate_payload("quiz", call(build_prompt(request))))
            valid += 1
        except Exception as exc:  # noqa: BLE001 - a failed quiz is a result, not a crash
            errors.append(f"{skill} quiz: {exc}")

        questions = entry["questions"]
        total += len(questions)
        for start in range(0, len(questions), 10):
            batch = questions[start : start + 10]
            asked = [{"prompt": q["prompt"], "options": q["options"]} for q in batch]
            prompt = (
                "Answer these multiple-choice questions. Return ONLY JSON shaped like "
                '{"questions": [{"correct_index": 0}]}, one item per question, in the same order. '
                "correct_index is the 0-based position of the right option.\n" + json.dumps(asked)
            )
            try:
                answers = call(prompt)["questions"]
                right += sum(a.get("correct_index") == q["correct_index"] for a, q in zip(answers, batch))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{skill} answers: {exc}")

    for error in errors:
        print(f"{mode}: {error}", file=sys.stderr)
    average = f"{sum(times) / len(times):.2f} s" if times else "no reply"
    return f"| {mode} | {valid}/{quizzes} | {right}/{total} | {average} |"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("modes", nargs="+", help="mock, gemini, groq or ollama")
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.one:
        print(score(args.modes[0]))
        return 0

    print("| Mode | Valid quizzes | Right answers | Average time |")
    print("|---|---|---|---|", flush=True)
    failed = 0
    for mode in args.modes:
        # Settings are read once at import, so each mode gets its own process.
        env = {**os.environ, "AI_PROVIDER_MODE": mode}
        failed |= subprocess.run([sys.executable, __file__, mode, "--one"], env=env).returncode
    return failed


if __name__ == "__main__":
    sys.exit(main())
