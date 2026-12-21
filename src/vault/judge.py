"""An LLM judge: Claude Sonnet 5.5 grades each answer against the expected answer.

Exact string checks miss correct answers that are worded differently ("a fortnight" for
"2 weeks"), so a stronger model compares meaning, using a short rubric and a fixed output
schema (structured output). The judge only sees the question, the expected answer and Vault's
answer, never the sources, so it grades correctness, not style.

A judge can be wrong too. Grade a sample by hand once and compare (see docs/CONCEPTS.md).
"""

from __future__ import annotations

from typing import Literal

import anthropic
from pydantic import BaseModel, Field

from vault.answer import cost_usd

JUDGE_MODEL = "claude-sonnet-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

JUDGE_SYSTEM = """\
You grade answers from a company HR assistant against a reference answer written by the
company. Grade only factual agreement with the reference, for the person who asked.

Rubric:
- correct: the answer states every key fact in the reference (numbers, limits, dates, yes/no),
  and says nothing that contradicts it. Extra true detail, different wording and units
  written differently ("a fortnight" for "2 weeks") are fine.
- partial: the main point is right but a key fact from the reference is missing, or it adds a
  claim that is probably wrong but minor.
- incorrect: the main point is wrong or missing, a key number or date is wrong, or the answer
  declines ("I don't know") when the reference has an answer.
"""


class Verdict(BaseModel):
    reasoning: str = Field(description="One or two sentences comparing the two answers.")
    verdict: Literal["correct", "partial", "incorrect"]


def build_judge_request(question: str, asker: str, expected: str, actual: str) -> dict:
    return {
        "model": JUDGE_MODEL,
        "max_tokens": 4000,
        "system": JUDGE_SYSTEM,
        "messages": [{"role": "user", "content": (
            f"Asked by: {asker}\nQuestion: {question}\n\n"
            f"Reference answer:\n{expected}\n\nAssistant's answer:\n{actual}"
        )}],
        "output_config": {"effort": "low"},
        "output_format": Verdict,
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
    }


def judge(client: anthropic.Anthropic, question: str, asker: str, expected: str,
          actual: str) -> tuple[Verdict | None, float]:
    """Returns the verdict (None if the judge declined or failed to parse) and its cost."""
    response = client.beta.messages.parse(**build_judge_request(question, asker, expected,
                                                                actual))
    cost = cost_usd(JUDGE_MODEL, response.usage)
    if response.stop_reason == "refusal" or response.parsed_output is None:
        return None, cost
    return response.parsed_output, cost
