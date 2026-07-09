"""
Generator — takes retrieved chunks + a user question, builds a grounded
prompt, and calls Groq to produce a cited answer. Explicitly refuses to
answer when there's no relevant context, instead of hallucinating.
"""

import sys
import os
import time

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import config
from groq import Groq


class Generator:
    def __init__(self):
        self.client = Groq(api_key=config.GROQ_API_KEY)

    def _build_prompt(self, question: str, chunks: list[dict]) -> str:
        """
        Numbers each chunk so the model can cite them as [1], [2], etc.
        This numbering is what lets us map citations back to source files.
        """
        context_blocks = []
        for i, chunk in enumerate(chunks):
            context_blocks.append(f"[{i+1}] (source: {chunk['source_filename']})\n{chunk['text']}")
        context_str = "\n\n".join(context_blocks)

        prompt = f"""You are a precise technical assistant. Answer the QUESTION using ONLY the CONTEXT below.

Rules:
- Cite the chunk number(s) you used, like [1] or [2][3], right after each claim.
- If the CONTEXT does not contain enough information to answer, say exactly:
  "I don't have enough information in the provided context to answer this."
- Do not use any knowledge outside the CONTEXT, even if you know the answer.
- Be concise and factual.

CONTEXT:
{context_str}

QUESTION: {question}

ANSWER:"""
        return prompt

    def generate(self, question: str, retrieval_result: dict) -> dict:
        """
        Produces a grounded answer. Returns the answer text, token usage,
        and generation latency — all required for logging.
        """
        chunks = retrieval_result["chunks"]

        # Hard stop: no relevant context found by the retriever at all.
        if not retrieval_result["has_relevant_context"] or not chunks:
            return {
                "answer": "I don't have enough information in the provided context to answer this.",
                "citations": [],
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "generation_latency_ms": 0.0,
            }

        prompt = self._build_prompt(question, chunks)

        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=config.GROQ_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=config.GROQ_TEMPERATURE,
        )
        latency_ms = (time.perf_counter() - start) * 1000

        answer_text = response.choices[0].message.content

        return {
            "answer": answer_text,
            "citations": [
                {"index": i + 1, "source_filename": c["source_filename"], "chunk_id": c["chunk_id"]}
                for i, c in enumerate(chunks)
            ],
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "generation_latency_ms": round(latency_ms, 2),
        }


# Quick manual test
if __name__ == "__main__":
    from retrieval.retriever import Retriever

    retriever = Retriever()
    generator = Generator()

    question = "What is self-attention in a Transformer?"
    retrieval_result = retriever.retrieve(question)
    gen_result = generator.generate(question, retrieval_result)

    print(f"\nQuestion: {question}")
    print(f"\nAnswer:\n{gen_result['answer']}")
    print(f"\nTokens: prompt={gen_result['prompt_tokens']}, completion={gen_result['completion_tokens']}")
    print(f"Generation latency: {gen_result['generation_latency_ms']}ms")
    print(f"\nCitations map to:")
    for c in gen_result["citations"]:
        print(f"  [{c['index']}] {c['source_filename']}")

    # Test the "no relevant context" path with an off-topic question
    print("\n" + "=" * 60)
    print("Testing off-topic question (should decline to answer):")
    off_topic_result = retriever.retrieve("What is the capital of France?")
    off_topic_gen = generator.generate("What is the capital of France?", off_topic_result)
    print(f"Answer: {off_topic_gen['answer']}")