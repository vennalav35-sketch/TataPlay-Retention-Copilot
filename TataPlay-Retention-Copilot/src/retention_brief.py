
import sys
import json
from pathlib import Path

import joblib
import pandas as pd

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

SUBSCRIBER_FILE = ROOT_DIR / "data/clean/subscribers_clean.csv"
RECHARGE_FILE = ROOT_DIR / "data/clean/recharges_clean.csv"
SEGMENT_FILE = ROOT_DIR / "outputs/customer_segments.csv"
REVENUE_FILE = ROOT_DIR / "outputs/revenue_at_risk_ranking.csv"
MODEL_FILE = ROOT_DIR / "outputs/churn_model.joblib"
OUTPUT_FILE = ROOT_DIR / "outputs/retention_briefs.jsonl"

HIGH_RISK_THRESHOLD = 0.65
MEDIUM_RISK_THRESHOLD = 0.35

sys.path.insert(0, str(ROOT_DIR))

from llm_client import call_llm
import mock_llm

from src.policy_rag import (
    build_policy_index,
    retrieve_policy_context
)


# --------------------------------------------------
# 2. RISK BAND CLASSIFICATION
# --------------------------------------------------

def assign_risk_band(probability):

    if probability >= HIGH_RISK_THRESHOLD:
        return "High"

    elif probability >= MEDIUM_RISK_THRESHOLD:
        return "Medium"

    return "Low"


# --------------------------------------------------
# 3. FAILED RECHARGE CALCULATION
# --------------------------------------------------

def calculate_failed_recharges(recharges):

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    # Use the latest date in the synthetic dataset
    # as the reference date for the six-month window.
    latest_date = recharges["recharge_date"].max()

    if pd.isna(latest_date):
        raise ValueError("No valid recharge dates found.")

    six_month_start = latest_date - pd.DateOffset(months=6)

    recent_recharges = recharges[
        (recharges["recharge_date"] > six_month_start)
        & (recharges["recharge_date"] <= latest_date)
    ].copy()

    failed_recharges = (
        recent_recharges[
            recent_recharges["status"].str.lower() == "failed"
        ]
        .groupby("subscriber_id")
        .size()
        .reset_index(name="failed_recharges_6m")
    )

    return failed_recharges, six_month_start, latest_date


# --------------------------------------------------
# 4. LOAD RETENTION POLICY CONTEXT
# --------------------------------------------------

def load_retention_policy(collection):

    question = (
        "Retention offers for high churn risk subscribers, "
        "loyalty discount, failed recharges, auto-renew setup call, "
        "free add-on pack and grace extension."
    )

    chunks = retrieve_policy_context(
        collection,
        question,
        top_k=3
    )

    # Keep only the actual retention policy document.
    retention_chunks = [
        chunk for chunk in chunks
        if Path(chunk["source"]).name
        == "retention_offers_policy.txt"
    ]

    if not retention_chunks:
        raise RuntimeError(
            "Could not retrieve retention_offers_policy.txt"
        )

    context_parts = []

    for chunk in retention_chunks:
        filename = Path(chunk["source"]).name

        context_parts.append(
            f"[{filename}]\n{chunk['text']}"
        )

    return "\n\n".join(context_parts)


# --------------------------------------------------
# 5. GENERATE ONE RETENTION BRIEF
# --------------------------------------------------

def generate_one_brief(subscriber, policy_context):

    system_prompt = """
You are the TATA PLAY RETENTION BRIEF assistant.

RETENTION BRIEF

Generate a concise retention recommendation using
the supplied subscriber facts and policy context.

Follow the policy exactly.
Do not invent discounts, offers, or eligibility rules.
Return only valid JSON with these fields:
subscriber_id, risk_band, recommended_action, policy_source.
"""

    user_prompt = f"""
subscriber_id: {subscriber['subscriber_id']}
risk_band: {subscriber['risk_band']}
tenure_months: {subscriber['tenure_months']}
failed_recharges_6m: {subscriber['failed_recharges_6m']}

POLICY CONTEXT:
{policy_context}
"""

    response = call_llm(
        system_prompt,
        user_prompt,
        max_tokens=250
    )

    try:
        brief = json.loads(response)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON returned for subscriber "
            f"{subscriber['subscriber_id']}: {response}"
        ) from error

    required_fields = [
        "subscriber_id",
        "risk_band",
        "recommended_action",
        "policy_source"
    ]

    for field in required_fields:
        if field not in brief:
            raise ValueError(
                f"Missing field '{field}' in brief for "
                f"{subscriber['subscriber_id']}"
            )

    return brief


# --------------------------------------------------
# 6. MAIN PIPELINE
# --------------------------------------------------

def main():

    print("=" * 60)
    print("TATA PLAY - RETENTION BRIEF GENERATOR")
    print("=" * 60)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Reset mock LLM call counter for reproducibility.
    mock_llm.reset()

    # Load datasets.
    print("\nLoading subscriber data...")

    subscribers = pd.read_csv(SUBSCRIBER_FILE)
    recharges = pd.read_csv(RECHARGE_FILE)
    segments = pd.read_csv(SEGMENT_FILE)
    revenue = pd.read_csv(REVENUE_FILE)

    model = joblib.load(MODEL_FILE)

    print("Subscribers:", len(subscribers))
    print("Recharges:", len(recharges))

    # Calculate failed recharges.
    print("\nCalculating failed recharges...")

    failed_counts, period_start, period_end = (
        calculate_failed_recharges(recharges)
    )

    subscribers = subscribers.merge(
        failed_counts,
        on="subscriber_id",
        how="left"
    )

    subscribers["failed_recharges_6m"] = (
        subscribers["failed_recharges_6m"]
        .fillna(0)
        .astype(int)
    )

    print(
        "Recharge analysis period:",
        period_start.date(),
        "to",
        period_end.date()
    )

    # Prepare model features exactly as during training.
    print("\nPredicting churn probabilities...")

    excluded_columns = [
        "subscriber_id",
        "churned",
        "closure_request_logged",
        "next_cycle_recharge_inr"
    ]

    X = subscribers.drop(
        columns=excluded_columns,
        errors="ignore"
    )

    probabilities = model.predict_proba(X)[:, 1]

    subscribers["churn_probability"] = probabilities

    subscribers["risk_band"] = (
        subscribers["churn_probability"]
        .apply(assign_risk_band)
    )

    # Add customer segment information.
    subscribers = subscribers.merge(
        segments[
            ["subscriber_id", "customer_segment"]
        ],
        on="subscriber_id",
        how="left"
    )

    # Add revenue risk information.
    subscribers = subscribers.merge(
        revenue[
            [
                "subscriber_id",
                "estimated_monthly_revenue_at_risk"
            ]
        ],
        on="subscriber_id",
        how="left"
    )

    subscribers["estimated_monthly_revenue_at_risk"] = (
        subscribers["estimated_monthly_revenue_at_risk"]
        .fillna(0)
    )

    # Build policy index.
    print("\nLoading policy index...")

    client, collection = build_policy_index()

    policy_context = load_retention_policy(collection)

    print("Retention policy retrieved successfully.")

    # Sort high-risk subscribers first.
    subscribers = subscribers.sort_values(
        by="churn_probability",
        ascending=False
    )

    # Generate briefs.
    print("\nGenerating retention briefs...\n")

    generated_count = 0
    failed_count = 0

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as output_file:

        for index, (_, row) in enumerate(
            subscribers.iterrows(),
            start=1
        ):

            subscriber = row.to_dict()

            try:

                brief = generate_one_brief(
                    subscriber,
                    policy_context
                )

                # Add supporting subscriber information.
                brief["churn_probability"] = round(
                    float(row["churn_probability"]), 4
                )

                brief["tenure_months"] = int(
                    row["tenure_months"]
                )

                brief["failed_recharges_6m"] = int(
                    row["failed_recharges_6m"]
                )

                brief["customer_segment"] = (
                    int(row["customer_segment"])
                    if pd.notna(row["customer_segment"])
                    else None
                )

                brief["monthly_recharge_inr"] = float(
                    row["monthly_recharge_inr"]
                )

                brief["estimated_monthly_revenue_at_risk"] = float(
                    row["estimated_monthly_revenue_at_risk"]
                )

                brief["closure_request_logged"] = str(
                    row["closure_request_logged"]
                )

                # Record policy eligibility separately from risk.
                brief["retention_eligible"] = bool(
                    row["risk_band"] == "High"
                    or str(row["closure_request_logged"]).lower()
                    == "yes"
                )

                output_file.write(
                    json.dumps(brief, ensure_ascii=False) + "\n"
                )

                generated_count += 1

                if generated_count % 100 == 0:
                    print(
                        f"Generated {generated_count} briefs..."
                    )

            except Exception as error:

                failed_count += 1

                print(
                    f"ERROR for {row['subscriber_id']}: {error}"
                )

    # Summary.
    print("\n" + "=" * 60)
    print("RETENTION BRIEF GENERATION SUMMARY")
    print("=" * 60)

    print("Total subscribers:", len(subscribers))
    print("Successfully generated:", generated_count)
    print("Failed:", failed_count)

    print("\nRisk band distribution:")
    print(
        subscribers["risk_band"]
        .value_counts()
        .to_string()
    )

    print("\nOutput saved to:")
    print(OUTPUT_FILE)

    print("\nRetention brief generation completed!")


if __name__ == "__main__":
    main()
