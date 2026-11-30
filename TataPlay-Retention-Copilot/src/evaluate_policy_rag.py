
import sys
from pathlib import Path

import pandas as pd

# Allow imports from the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from llm_client import call_llm
from src.policy_rag import build_policy_index, retrieve_policy_context


# Maximum accepted ChromaDB distance.
# Higher distances indicate less relevant results.
MAX_DISTANCE = 0.68


def answer_policy_question(collection, question):
    """Retrieve relevant policy context and generate a grounded answer."""

    retrieved_chunks = retrieve_policy_context(
        collection,
        question,
        top_k=3
    )

    # Filter out chunks that are not sufficiently relevant.
    retrieved_chunks = [
        chunk for chunk in retrieved_chunks
        if chunk["distance"] < MAX_DISTANCE
    ]

    # Never generate an answer without relevant policy context.
    if not retrieved_chunks:
        return (
            "I don't have enough information to answer that.",
            []
        )

    context_parts = []

    for chunk in retrieved_chunks:
        source = Path(chunk["source"]).name

        context_parts.append(
            f"[{source}]\n{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    system_prompt = """
You are the TATA PLAY POLICY ASSISTANT.

Answer only using the supplied policy context.
Do not invent policy details, fees, timelines, or rules.

If the context does not contain the answer, respond:
I don't have enough information to answer that.
"""

    user_prompt = f"""
CONTEXT:
{context}

QUESTION: {question}
"""

    answer = call_llm(
        system_prompt,
        user_prompt,
        max_tokens=600
    )

    sources = sorted({
        Path(chunk["source"]).name
        for chunk in retrieved_chunks
    })

    return answer, sources


def main():
    print("=" * 60)
    print("TATA PLAY POLICY RAG - EVALUATION")
    print("=" * 60)

    evaluation_file = (
        PROJECT_ROOT / "data" / "raw" / "policy_eval.csv"
    )

    output_file = (
        PROJECT_ROOT / "outputs" / "rag_eval.csv"
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    evaluation_data = pd.read_csv(evaluation_file)

    print("\nBuilding policy index...")

    client, collection = build_policy_index()

    results = []

    print("\nEvaluating questions...\n")

    for index, row in evaluation_data.iterrows():

        question = str(row["question"])

        expected_file = (
            str(row["expected_file"])
            if pd.notna(row["expected_file"])
            else ""
        )

        expected_fact = (
            str(row["expected_fact"])
            if pd.notna(row["expected_fact"])
            else ""
        )

        answer, sources = answer_policy_question(
            collection,
            question
        )

        # Evaluate policy questions.
        if expected_file:

            retrieval_pass = (
                Path(expected_file).name in sources
            )

            answer_pass = (
                expected_fact.lower() in answer.lower()
            )

            passed = retrieval_pass and answer_pass

        # Evaluate out-of-scope questions.
        else:

            retrieval_pass = None

            answer_pass = (
                "don't have enough information" in answer.lower()
                or "do not have enough information" in answer.lower()
            )

            passed = answer_pass

        results.append({
            "question": question,
            "expected_file": expected_file,
            "retrieved_sources": "; ".join(sources),
            "expected_fact": expected_fact,
            "answer": answer,
            "retrieval_pass": retrieval_pass,
            "answer_pass": answer_pass,
            "passed": passed
        })

        status = "PASS" if passed else "CHECK"

        print(
            f"{index + 1:02d}. [{status}] {question}"
        )

        print(f"    Answer: {answer}")
        print(f"    Sources: {', '.join(sources) if sources else 'None'}")
        print()

    # Save evaluation results.
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_file,
        index=False
    )

    # Print summary.
    total = len(results_df)
    passed_count = int(results_df["passed"].sum())
    failed_count = total - passed_count

    pass_rate = (
        passed_count / total * 100
        if total > 0 else 0
    )

    print("=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(f"Total questions: {total}")
    print(f"Passed: {passed_count}")
    print(f"Needs review: {failed_count}")
    print(f"Pass rate: {pass_rate:.2f}%")

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
