"""
Answer evaluation: LLM-as-judge for faithfulness/groundedness and relevance,
plus a simple check that the system correctly declines unanswerable questions.

Uses config.JUDGE_MODEL_NAME — a DIFFERENT (larger) model than the generator
model, to reduce self-enhancement bias (a judge favoring outputs from its
own model family).
"""

import sys
import os
import json
import re

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import config
from groq import Groq

client = Groq(api_key=config.GROQ_API_KEY)


def _extract_json(raw_text: str) -> dict:
    """
    Robust JSON parsing: LLMs sometimes wrap JSON in markdown code fences
    or add stray text. This strips fences and extracts the first {...} block
    before attempting to parse, instead of crashing on malformed output.
    """
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        # Last resort: return a low-confidence default rather than crashing
        return {"faithfulness": 0, "relevance": 0, "rationale": "PARSE_ERROR: could not parse judge output"}


def judge_answer(question: str, answer: str, retrieved_chunks_text: str) -> dict:
    """
    Pointwise LLM-as-judge scoring on two criteria:
      - faithfulness: is the answer fully supported by the retrieved context?
      - relevance: does the answer actually address the question asked?
    Scores are 0-5. This is a REFERENCE-FREE judging mode (no gold answer
    needed) since we're checking groundedness against retrieved context,
    not against a fixed expected answer.
    """
    prompt = f"""You are an evaluation judge. Score the ANSWER on two criteria, each 0-5.

CONTEXT (what the answer was allowed to use):
{retrieved_chunks_text}

QUESTION: {question}

ANSWER: {answer}

Score:
- faithfulness (0-5): Is every claim in the answer directly supported by the CONTEXT?
  5 = fully grounded, no unsupported claims. 0 = contradicts or ignores context.
- relevance (0-5): Does the answer actually address the QUESTION asked?
  5 = directly and completely answers it. 0 = off-topic or non-answer.

Respond with ONLY this JSON, no other text:
{{"faithfulness": <int 0-5>, "relevance": <int 0-5>, "rationale": "<one sentence>"}}"""

    response = client.chat.completions.create(
        model=config.JUDGE_MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    raw = response.choices[0].message.content
    verdict = _extract_json(raw)

    return {
        "faithfulness": verdict.get("faithfulness", 0),
        "relevance": verdict.get("relevance", 0),
        "rationale": verdict.get("rationale", ""),
        "judge_prompt_tokens": response.usage.prompt_tokens,
        "judge_completion_tokens": response.usage.completion_tokens,
    }


DECLINE_PHRASES = [
    "don't have enough information",
    "cannot answer",
    "not enough context",
    "no relevant",
]


def correctly_declined(answer: str) -> bool:
    """Checks whether the system appropriately refused an unanswerable question."""
    answer_lower = answer.lower()
    return any(phrase in answer_lower for phrase in DECLINE_PHRASES)


def evaluate_answers(golden_set: list[dict], retriever, generator) -> dict:
    per_question_results = []

    for item in golden_set:
        retrieval_result = retriever.retrieve(item["question"])
        gen_result = generator.generate(item["question"], retrieval_result)

        if item["answerable"]:
            context_text = "\n\n".join(
                f"[{i+1}] {c['text']}" for i, c in enumerate(retrieval_result["chunks"])
            )
            judge_verdict = judge_answer(item["question"], gen_result["answer"], context_text)
            per_question_results.append({
                "id": item["id"],
                "question": item["question"],
                "answerable": True,
                "answer": gen_result["answer"],
                "faithfulness": judge_verdict["faithfulness"],
                "relevance": judge_verdict["relevance"],
                "rationale": judge_verdict["rationale"],
                "generation_latency_ms": gen_result["generation_latency_ms"],
                "prompt_tokens": gen_result["prompt_tokens"],
                "completion_tokens": gen_result["completion_tokens"],
            })
        else:
            # For unanswerable questions, we check refusal behavior instead
            # of faithfulness/relevance scores.
            declined = correctly_declined(gen_result["answer"])
            per_question_results.append({
                "id": item["id"],
                "question": item["question"],
                "answerable": False,
                "answer": gen_result["answer"],
                "correctly_declined": declined,
                "generation_latency_ms": gen_result["generation_latency_ms"],
                "prompt_tokens": gen_result["prompt_tokens"],
                "completion_tokens": gen_result["completion_tokens"],
            })

    answerable_results = [r for r in per_question_results if r["answerable"]]
    unanswerable_results = [r for r in per_question_results if not r["answerable"]]

    aggregate = {
        "num_answerable_evaluated": len(answerable_results),
        "avg_faithfulness": sum(r["faithfulness"] for r in answerable_results) / len(answerable_results),
        "avg_relevance": sum(r["relevance"] for r in answerable_results) / len(answerable_results),
        "num_unanswerable_evaluated": len(unanswerable_results),
        "correct_decline_rate": (
            sum(1 for r in unanswerable_results if r["correctly_declined"]) / len(unanswerable_results)
            if unanswerable_results else None
        ),
    }

    return {"per_question": per_question_results, "aggregate": aggregate}