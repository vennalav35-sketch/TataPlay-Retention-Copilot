
import re
from pathlib import Path
from typing import Optional

import pandas as pd
from pydantic import BaseModel, Field, ValidationError


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "tickets.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Pydantic schema for extracted ticket information
class ExtractedTicket(BaseModel):
    ticket_id: str
    subscriber_id: Optional[str] = None
    recharge_amount_inr: Optional[float] = Field(default=None, ge=0)
    mobile_number: Optional[str] = None
    category: str
    issue_keywords: list[str] = Field(default_factory=list)


def extract_subscriber_id(text: str):
    match = re.search(r"\bTP\d{5}\b", text.upper())
    return match.group(0) if match else None


def extract_amount(text: str):
    patterns = [
        r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d{1,2})?)",
        r"([\d,]+(?:\.\d{1,2})?)\s*(?:rs\.?|inr|rupees)\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return float(match.group(1).replace(",", ""))

    return None


def extract_mobile_number(text: str):
    match = re.search(r"\b[6-9]\d{9}\b", text)
    return match.group(0) if match else None


def extract_category(text: str):
    text = text.lower()

    category_keywords = {
        "billing": [
            "bill", "billing", "payment", "recharge",
            "refund", "deducted", "charged",
        ],
        "cancellation": [
            "cancel", "cancellation", "disconnect",
            "closure", "stop service",
        ],
        "plan_change": [
            "plan", "upgrade", "downgrade",
            "change package", "channels",
        ],
        "signal": [
            "signal", "no signal", "screen",
            "dish", "connection", "picture",
        ],
    }

    scores = {}

    for category, keywords in category_keywords.items():
        scores[category] = sum(
            1 for keyword in keywords if keyword in text
        )

    best_category = max(scores, key=scores.get)

    if scores[best_category] == 0:
        return "unknown"

    return best_category


def extract_issue_keywords(text: str):
    keywords = [
        "recharge",
        "payment",
        "refund",
        "billing",
        "signal",
        "channels",
        "plan",
        "cancellation",
        "cancel",
        "upgrade",
        "deducted",
        "connection",
        "error",
        "service",
    ]

    text_lower = text.lower()

    return [
        keyword
        for keyword in keywords
        if keyword in text_lower
    ]


def main():
    print("=" * 55)
    print("TATA PLAY TICKET INFORMATION EXTRACTION")
    print("=" * 55)

    # Load tickets
    print("\nLoading support tickets...")
    df = pd.read_csv(DATA_PATH)

    print("Total tickets:", len(df))

    extracted_records = []
    validation_errors = []

    # Extract and validate each ticket
    for _, row in df.iterrows():
        ticket_text = str(row["text"])

        extracted_data = {
            "ticket_id": str(row["ticket_id"]),
            "subscriber_id": extract_subscriber_id(ticket_text),
            "recharge_amount_inr": extract_amount(ticket_text),
            "mobile_number": extract_mobile_number(ticket_text),
            "category": extract_category(ticket_text),
            "issue_keywords": extract_issue_keywords(ticket_text),
        }

        try:
            validated_ticket = ExtractedTicket(**extracted_data)
            extracted_records.append(
                validated_ticket.model_dump()
            )

        except ValidationError as error:
            validation_errors.append({
                "ticket_id": str(row["ticket_id"]),
                "error": str(error),
            })

    # Convert extracted records to DataFrame
    results = pd.DataFrame(extracted_records)

    # Save extracted information
    output_path = OUTPUT_DIR / "ticket_extraction_results.csv"
    results.to_csv(output_path, index=False)

    # Save validation errors if any
    errors_path = OUTPUT_DIR / "ticket_validation_errors.csv"

    pd.DataFrame(validation_errors).to_csv(
        errors_path,
        index=False,
    )

    # Print summary
    print("\nEXTRACTION SUMMARY")
    print("Tickets processed:", len(df))
    print("Successfully validated:", len(results))
    print("Validation errors:", len(validation_errors))

    print("\nCategory distribution:")
    print(results["category"].value_counts().to_string())

    print("\nSample extracted tickets:")
    print(results.head(5).to_string(index=False))

    print("\n" + "=" * 55)
    print("TICKET EXTRACTION COMPLETED!")
    print("=" * 55)

    print("\nSaved files:")
    print(output_path)
    print(errors_path)


if __name__ == "__main__":
    main()
