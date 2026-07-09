"""
Main evaluation harness — runs retrieval + answer evaluation end to end
and writes a single results JSON file, plus prints a summary to console.
"""

import sys
import os
import json
from datetime import datetime

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import config
from retrieval.retriever import Retriever
from generation.generator import Generator
from evaluation.retrieval_metrics import evaluate_retrieval
from evaluation.answer_metrics import evaluate_answers


def main():
    os.makedirs(config.EVAL_RESULTS_DIR, exist_ok=True)

    golden_set_path = os.path.join(os.path.dirname(__file__), "golden_set.json")
    with open(golden_set_path, "r") as f:
        golden_set = json.load(f)

    print(f"Loaded {len(golden_set)} golden questions.\n")

    retriever = Retriever()
    generator = Generator()

    print("=" * 60)
    print("RUNNING RETRIEVAL EVALUATION")
    print("=" * 60)
    retrieval_results = evaluate_retrieval(golden_set, retriever)
    for k, v in retrieval_results["aggregate"].items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\n" + "=" * 60)
    print("RUNNING ANSWER EVALUATION (this calls the LLM judge — may take a minute)")
    print("=" * 60)
    answer_results = evaluate_answers(golden_set, retriever, generator)
    for k, v in answer_results["aggregate"].items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Combine and save
    final_results = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "embedding_model": config.EMBEDDING_MODEL_NAME,
            "generator_model": config.GROQ_MODEL_NAME,
            "judge_model": config.JUDGE_MODEL_NAME,
            "chunk_size": config.DEFAULT_CHUNK_SIZE,
            "chunk_overlap": config.DEFAULT_CHUNK_OVERLAP,
            "top_k": config.DEFAULT_TOP_K,
        },
        "retrieval": retrieval_results,
        "answers": answer_results,
    }

    output_path = os.path.join(config.EVAL_RESULTS_DIR, "eval_results.json")
    with open(output_path, "w") as f:
        json.dump(final_results, f, indent=2)

    print(f"\nFull results saved to: {output_path}")


if __name__ == "__main__":
    main()