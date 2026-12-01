
import json
import sys
from pathlib import Path
from uuid import uuid4

import joblib

# =========================================================
# PROJECT PATHS
# =========================================================

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"

CLASSIFIER_FILE = OUTPUT_DIR / "ticket_classifier.joblib"
RETENTION_FILE = OUTPUT_DIR / "retention_briefs.jsonl"

sys.path.insert(0, str(ROOT_DIR))

from llm_client import call_llm

from src.ticket_extractor import (
    ExtractedTicket,
    extract_subscriber_id,
    extract_amount,
    extract_mobile_number,
    extract_category,
    extract_issue_keywords,
)

from src.policy_rag import (
    build_policy_index,
    retrieve_policy_context,
)


# =========================================================
# LOAD TICKET CLASSIFIER
# =========================================================

def load_ticket_classifier():

    if not CLASSIFIER_FILE.exists():
        raise FileNotFoundError(
            f"Ticket classifier not found: {CLASSIFIER_FILE}\n"
            "Run python src/ticket_classifier.py first."
        )

    return joblib.load(CLASSIFIER_FILE)


# =========================================================
# TICKET CATEGORY PREDICTION
# =========================================================

def predict_ticket_category(model, ticket_text):

    text = ticket_text.lower()

    signal_keywords = [
        "no signal",
        "signal lost",
        "weak signal",
        "signal issue",
        "picture freezing",
        "screen goes black",
        "black screen",
        "pixelation",
        "set top box error",
        "set-top box error",
        "error e58",
        "error e57",
        "error e61",
        "error e81",
        "error e85",
    ]

    if any(keyword in text for keyword in signal_keywords):
        return "signal"

    return model.predict([ticket_text])[0]


# =========================================================
# FEATURE 1: TICKET CLASSIFICATION AND EXTRACTION
# =========================================================

def classify_and_extract_ticket(model, ticket_text):

    predicted_category = predict_ticket_category(
        model,
        ticket_text
    )

    extracted_ticket = ExtractedTicket(
        ticket_id="LIVE-" + uuid4().hex[:8].upper(),
        subscriber_id=extract_subscriber_id(ticket_text),
        recharge_amount_inr=extract_amount(ticket_text),
        mobile_number=extract_mobile_number(ticket_text),
        category=extract_category(ticket_text),
        issue_keywords=extract_issue_keywords(ticket_text),
    )

    print("\n" + "=" * 60)
    print("TICKET CLASSIFICATION")
    print("=" * 60)

    print("Predicted category:", predicted_category)
    print("\nEXTRACTED TICKET DETAILS")

    print(json.dumps(extracted_ticket.model_dump(), indent=4))

    return predicted_category, extracted_ticket


# =========================================================
# FEATURE 2: POLICY QUESTION ANSWERING USING RAG
# =========================================================

POLICY_SYSTEM_PROMPT = """
POLICY ASSISTANT

You are a Tata Play policy assistant.

Answer only using the policy context provided.

Use the retrieved policy documents to answer the question accurately.

Do not invent policies, prices, eligibility rules, benefits or timelines.

If the answer is not available in the context, respond exactly:
I don't have enough information to answer that.

Keep answers clear, concise and easy to understand.
"""


def ask_grounded_policy_question(context, question):
    """Ask the mock LLM using retrieved policy context."""

    user_prompt = (
        "CONTEXT:\n"
        f"{context}\n\n"
        "QUESTION:\n"
        f"{question}"
    )

    return call_llm(
        POLICY_SYSTEM_PROMPT,
        user_prompt,
        max_tokens=600
    )


def answer_policy_question(collection, question):

    print("\nSearching policy documents...")

    chunks = retrieve_policy_context(
        collection,
        question,
        top_k=10
    )

    if not chunks:

        print("\nAnswer:")
        print("I don't have enough information to answer that.")
        return

    # -----------------------------------------------------
    # DISPLAY RETRIEVAL SCORES
    # -----------------------------------------------------

    print("\nDEBUG: Retrieved policy similarity scores")

    for chunk in chunks:

        distance = float(chunk.get("distance", 1.0))

        similarity = chunk.get("similarity")

        if similarity is None:
            similarity = 1 - distance

        chunk["similarity"] = float(similarity)

        print(
            f"Source: {chunk.get('source', 'Unknown')} | "
            f"Chunk: {chunk.get('chunk', 'Unknown')} | "
            f"Distance: {distance:.4f} | "
            f"Similarity: {similarity:.4f}"
        )

    # -----------------------------------------------------
    # CHECK BEST RETRIEVAL SCORE
    # -----------------------------------------------------

    SIMILARITY_THRESHOLD = 0.32

    best_similarity = max(
        chunk["similarity"] for chunk in chunks
    )

    if best_similarity < SIMILARITY_THRESHOLD:

        print("\n" + "=" * 60)
        print("POLICY ASSISTANT ANSWER")
        print("=" * 60)

        print("I don't have enough information to answer that.")
        return

    # -----------------------------------------------------
    # BUILD CONTEXT USING TOP 10 RETRIEVED CHUNKS
    # -----------------------------------------------------

    context_parts = []

    for chunk in chunks:

        source = Path(
            chunk.get("source", "Unknown policy file")
        ).name

        document_text = (
            chunk.get("text")
            or chunk.get("document")
            or chunk.get("content")
            or ""
        )

        if document_text:

            context_parts.append(
                f"[{source}]\n{document_text}"
            )

    if not context_parts:

        print("\nAnswer:")
        print("I don't have enough information to answer that.")
        return

    context = "\n\n".join(context_parts)

    # -----------------------------------------------------
    # GENERATE GROUNDED ANSWER
    # -----------------------------------------------------

    final_answer = ask_grounded_policy_question(
        context,
        question
    ).strip()

    if not final_answer:

        final_answer = (
            "I don't have enough information to answer that."
        )

    # -----------------------------------------------------
    # DISPLAY ANSWER
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("POLICY ASSISTANT ANSWER")
    print("=" * 60)

    print(final_answer)

    print("\nRetrieved policy sources:")

    displayed_sources = sorted({
        chunk.get("source", "Unknown")
        for chunk in chunks
    })

    for source in displayed_sources:
        print("-", source)

    print("\nRetrieval similarity scores:")

    for chunk in chunks:

        print(
            f"- {chunk.get('source', 'Unknown')}: "
            f"{chunk['similarity']:.4f}"
        )


# =========================================================
# FEATURE 3: RETENTION BRIEF LOOKUP
# =========================================================

def load_retention_briefs():

    if not RETENTION_FILE.exists():

        raise FileNotFoundError(
            f"Retention briefs not found: {RETENTION_FILE}\n"
            "Run python src/retention_brief.py first."
        )

    briefs = {}

    with RETENTION_FILE.open("r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            brief = json.loads(line)

            subscriber_id = brief["subscriber_id"].upper()
            briefs[subscriber_id] = brief

    return briefs


def get_retention_brief(briefs, subscriber_id):

    subscriber_id = subscriber_id.strip().upper()
    brief = briefs.get(subscriber_id)

    print("\n" + "=" * 60)
    print("SUBSCRIBER RETENTION BRIEF")
    print("=" * 60)

    if brief is None:

        print("Subscriber ID not found.")
        return

    print("Subscriber ID:", brief["subscriber_id"])
    print("Risk band:", brief["risk_band"])
    print("Churn probability:", brief["churn_probability"])
    print("Customer segment:", brief["customer_segment"])
    print("Tenure:", brief["tenure_months"], "months")

    print(
        "Failed recharges in last 6 months:",
        brief["failed_recharges_6m"]
    )

    print("Monthly recharge: ₹", brief["monthly_recharge_inr"])

    print(
        "Estimated monthly revenue at risk: ₹",
        brief["estimated_monthly_revenue_at_risk"]
    )

    print("Closure request:", brief["closure_request_logged"])
    print("Retention eligible:", brief["retention_eligible"])

    print("\nRecommended action:")
    print(brief["recommended_action"])

    print("\nPolicy source:")
    print(brief["policy_source"])


# =========================================================
# MAIN APPLICATION
# =========================================================

def main():

    print("=" * 60)
    print("TATA PLAY SUBSCRIBER RETENTION & SUPPORT COPILOT")
    print("=" * 60)

    print("\nLoading ticket classifier...")

    ticket_model = load_ticket_classifier()

    print("Ticket classifier loaded successfully.")

    print("\nLoading retention briefs...")

    retention_briefs = load_retention_briefs()

    print(
        f"{len(retention_briefs)} retention briefs loaded successfully."
    )

    print("\nLoading policy knowledge base...")

    _, policy_collection = build_policy_index()

    print("Policy knowledge base loaded successfully.")

    while True:

        print("\n" + "=" * 60)
        print("MAIN MENU")
        print("=" * 60)

        print("1. Classify and extract a customer ticket")
        print("2. Ask a question about company policies")
        print("3. View a subscriber retention brief")
        print("4. Exit")

        choice = input("\nEnter your choice (1-4): ").strip()

        if choice == "1":

            ticket_text = input(
                "\nEnter customer ticket text:\n"
            ).strip()

            if not ticket_text:

                print("Ticket text cannot be empty.")
                continue

            try:

                classify_and_extract_ticket(
                    ticket_model,
                    ticket_text
                )

            except Exception as error:

                print("Ticket processing failed:", error)

        elif choice == "2":

            question = input(
                "\nEnter your policy question:\n"
            ).strip()

            if not question:

                print("Question cannot be empty.")
                continue

            try:

                answer_policy_question(
                    policy_collection,
                    question
                )

            except Exception as error:

                print("Policy question failed:", error)

        elif choice == "3":

            subscriber_id = input(
                "\nEnter subscriber ID (example: TP00038): "
            ).strip()

            if not subscriber_id:

                print("Subscriber ID cannot be empty.")
                continue

            get_retention_brief(
                retention_briefs,
                subscriber_id
            )

        elif choice == "4":

            print("\nThank you for using Tata Play Copilot!")
            break

        else:

            print(
                "\nInvalid choice. Please enter 1, 2, 3 or 4."
            )


# =========================================================
# APPLICATION ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()
