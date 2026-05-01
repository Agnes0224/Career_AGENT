"""Command-line entry point for running the Career Agent on sample data."""

from __future__ import annotations

import json
import sys

from core.config import DATA_DIR
from core.graph import run_career_agent


def load_sample_inputs() -> tuple[str, list[str]]:
    resume = (DATA_DIR / "sample_resume.txt").read_text(encoding="utf-8")
    jd_texts = []
    with (DATA_DIR / "sample_jobs.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                jd_texts.append(json.loads(line)["text"])
    return resume, jd_texts


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    resume, jd_texts = load_sample_inputs()
    result = run_career_agent(
        {
            "resume_text": resume,
            "jd_texts": jd_texts,
            "target_role": "AI Agent Intern",
        }
    )
    print(json.dumps(result.get("final_report", result), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
