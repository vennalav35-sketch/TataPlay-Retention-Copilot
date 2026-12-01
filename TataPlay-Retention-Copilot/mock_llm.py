
"""
mock_llm.py

Deterministic, offline stand-in for a hosted chat-completion API.
No API key, network connection, or cost is required.

Supports:
    TICKET CLASSIFIER
    TICKET EXTRACTOR
    POLICY ASSISTANT
    RETENTION BRIEF

The response follows an OpenRouter-style chat completion structure.
"""

import json as _json
import math
import re
import zlib


URL = "https://openrouter.ai/api/v1/chat/completions"

_state = {"calls": 0}


def reset():
    """Reset the API call counter."""
    _state["calls"] = 0


class Response:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body
        self.text = _json.dumps(body)

    def json(self):
        return self._body


def est_tokens(text):
    """Estimate tokens using whitespace-separated words."""
    return math.ceil(len((text or "").split()) * 1.3)


# --------------------------------------------------
# TICKET CLASSIFICATION
# --------------------------------------------------

LABELS = ["billing", "signal", "plan_change", "cancellation"]

KW = {
    "billing": {
        "charged", "deducted", "payment", "bill",
        "refund", "recharge", "money", "amount"
    },
    "signal": {
        "signal", "picture", "freezing", "pixelation",
        "screen", "channels", "box"
    },
    "plan_change": {
        "plan", "upgrade", "pack", "switch", "add"
    },
    "cancellation": {
        "cancel", "close", "closing", "stop", "disconnect"
    }
}

STOP = {
    "the", "a", "an", "is", "of", "to", "for", "in",
    "on", "how", "what", "when", "who", "are", "do",
    "does", "i", "my", "be", "can", "after", "from",
    "it", "or", "and", "at", "by", "which", "why",
    "if", "than", "that", "me", "you", "this", "with",
    "was", "but", "not", "no", "have", "has", "am",
    "your", "please", "help"
}


def _words(t):
    return set(
        re.findall(r"[a-z]+", (t or "").lower())
    )


def _stems(t):
    return {
        w[:5]
        for w in re.findall(r"[a-z]+", (t or "").lower())
        if w not in STOP
    }


def _keyword_label(text):
    words = _words(text)

    for label in LABELS:
        matched = KW[label] & words

        if matched:
            return label, sorted(matched)[0]

    return "billing", "the issue"


def _classify(system, user):
    pairs = re.findall(
        r"Ticket:\s*(.+)\n\s*Label:\s*(\w+)",
        system
    )

    user_words = _words(user)

    score = {
        label: float(len(KW[label] & user_words))
        for label in LABELS
    }

    first_kw = {
        label: (sorted(KW[label] & user_words) or ["the issue"])[0]
        for label in LABELS
    }

    if pairs:
        seen = {}

        for ticket, label in pairs:
            for word in _words(ticket) - STOP:
                seen.setdefault(word, set()).add(label)

        for word in user_words - STOP:
            if word in seen and len(seen[word]) == 1:
                label = next(iter(seen[word]))
                score[label] = score.get(label, 0) + 2.0

    best = max(
        LABELS,
        key=lambda label: (score[label], -LABELS.index(label))
    )

    label = best if score[best] > 0 else "billing"

    if re.search(r"only the label", system, re.I):
        return label

    return (
        f"This looks like a {label.replace('_', ' ')} ticket "
        f"because the customer mentions {first_kw[label]}."
    )


# --------------------------------------------------
# TICKET INFORMATION EXTRACTION
# --------------------------------------------------

def _extract(msgs):
    user_msgs = [
        message["content"]
        for message in msgs
        if message["role"] == "user"
    ]

    ticket = user_msgs[0]

    retry = any(
        message.startswith("VALIDATION ERROR")
        for message in user_msgs[1:]
    )

    if ticket.strip() in ("", "..."):
        return "I am unable to extract anything from this ticket."

    subscriber_id = re.search(r"TP\d{5}", ticket)

    category, _ = _keyword_label(ticket)

    low = ticket.lower()

    urgency = (
        5 if re.search(r"urgent|immediately|third time", low)
        else 4 if re.search(r"no signal|freezing|not active|still off", low)
        else 2
    )

    record = {
        "subscriber_id": (
            subscriber_id.group(0) if subscriber_id else None
        ),
        "category": category,
        "urgency": urgency,
        "wants_refund": bool(
            re.search(
                r"refund|money|deduct|charged twice|extra amount",
                low
            )
        )
    }

    g = 99 if retry else zlib.crc32(ticket.encode()) % 12

    if g == 0:
        record["urgency"] = 7

    elif g == 1:
        record["category"] = "Billing Issue"

    elif g == 2:
        return (
            "Sure! Here is the extracted record: "
            + _json.dumps(record).replace('"', "'")
        )

    return _json.dumps(record)


# --------------------------------------------------
# POLICY QUESTION PARAPHRASING
# --------------------------------------------------

PARAPHRASE = [
    (r"\bcancellation\b|\bcancel\b", "closure"),
    (r"\btop-?up\b|\btopped up\b|\btop up\b", "recharge"),
    (r"\bmoney\b", "amount"),
    (r"\bdeducted\b", "debited"),
    (r"\bback to back\b", "another"),
    (r"\bget it back\b", "returned"),
    (r"\bcheaper\b", "downgrade"),
    (r"\bextra channel packs\b", "add-on packs"),
    (r"\bat once\b", "at a time"),
    (r"\bkeep\b", "hold"),
    (r"\bcustomers?\b", "subscriber"),
    (r"long-term", "tenure"),
    (r"likely to leave", "High risk"),
    (r"breaking up|freezing", "pixelation"),
    (r"\bpicture\b", "signal")
]


def _paraphrase(question):
    """Replace common alternative wording with policy terms."""

    for pattern, replacement in PARAPHRASE:
        question = re.sub(
            pattern,
            replacement,
            question,
            flags=re.I
        )

    return question


# --------------------------------------------------
# POLICY DOCUMENT HELPERS
# --------------------------------------------------

def _merge_overlapping_chunks(chunks):
    """Combine chunks belonging to the same policy document."""

    merged = ""

    for chunk in chunks:
        chunk = chunk.strip()

        if not chunk:
            continue

        if not merged:
            merged = chunk
            continue

        if chunk in merged:
            continue

        if merged in chunk:
            merged = chunk
            continue

        max_overlap = min(len(merged), len(chunk))

        overlap = 0

        for size in range(max_overlap, 0, -1):
            if merged[-size:] == chunk[:size]:
                overlap = size
                break

        if overlap:
            merged += chunk[overlap:]
        else:
            merged += "\n" + chunk

    return merged


def _extract_sentences(text):
    """Split policy text into readable sentences."""

    return [
        sentence.strip()
        for sentence in re.split(
            r"(?<=[.!?])\s+",
            text.strip()
        )
        if sentence.strip()
    ]


# --------------------------------------------------
# POLICY ASSISTANT
# --------------------------------------------------

def _policy(system, user):

    grounded = (
        re.search(r"\bonly\b", system, re.I)
        and re.search(r"context", system, re.I)
    )

    match = re.search(
        r"CONTEXT:\s*(.*?)\s*QUESTION:\s*(.*)",
        user,
        re.S
    )

    context, question = (
        (match.group(1), match.group(2))
        if match
        else ("", user)
    )

    if not grounded or not context.strip():
        return "I don't have enough information to answer that."

    # Extract policy source blocks.
    context_blocks = re.findall(
        r"\[([^\]]+)\]\s*(.*?)(?=\n\[|\Z)",
        context,
        re.S
    )

    if not context_blocks:
        return "I don't have enough information to answer that."

    # Group chunks belonging to the same source file.
    source_chunks = {}

    for source, chunk_text in context_blocks:
        source_chunks.setdefault(source, []).append(
            chunk_text.strip()
        )

    # Merge overlapping chunks and extract sentences.
    source_sentences = {}

    for source, chunks in source_chunks.items():

        merged_text = _merge_overlapping_chunks(chunks)

        sentences = _extract_sentences(merged_text)

        if sentences:
            source_sentences[source] = sentences

    if not source_sentences:
        return "I don't have enough information to answer that."

    # Normalize the user's question.
    question_words = _stems(
        _paraphrase(question)
    )

    if not question_words:
        return "I don't have enough information to answer that."

    # Calculate how frequently each question word appears.
    all_sentences = [
        sentence
        for sentences in source_sentences.values()
        for sentence in sentences
    ]

    document_frequency = {
        word: sum(
            word in _stems(sentence)
            for sentence in all_sentences
        )
        for word in question_words
    }

    # Calculate relevance separately for each policy document.
    source_scores = {}

    for source, sentences in source_sentences.items():

        total_score = 0.0

        for sentence in sentences:

            sentence_words = _stems(sentence)

            score = sum(
                1.0 / document_frequency[word]
                for word in question_words & sentence_words
                if document_frequency[word] > 0
            )

            total_score += score

        source_scores[source] = total_score

    if not source_scores:
        return "I don't have enough information to answer that."

    # Select the most relevant policy document.
    best_source = max(
        source_scores,
        key=source_scores.get
    )

    if source_scores[best_source] <= 0.0:
        return "I don't have enough information to answer that."

    # Return the complete matching policy document.
    return " ".join(
        source_sentences[best_source]
    )


# --------------------------------------------------
# RETENTION BRIEF
# --------------------------------------------------

def _brief(user):

    facts = dict(
        re.findall(
            r"^(\w+):[ \t]*(\S.*)$",
            user.split("POLICY CONTEXT:")[0],
            re.M
        )
    )

    context = user.split("POLICY CONTEXT:")[-1]

    blocks = re.split(
        r"(?=\[[^\]]+\.txt\])",
        context
    )

    band = facts.get("risk_band", "")

    tenure = int(
        facts.get("tenure_months", "0")
    )

    failed_recharges = int(
        facts.get("failed_recharges_6m", "0")
    )

    def find(phrase):

        for block in blocks:

            if phrase in block:

                match = re.match(
                    r"\[([^\]]+\.txt)\]",
                    block.strip()
                )

                return match.group(1) if match else "unknown"

        return None

    rules = []

    if band == "High" and failed_recharges >= 3:

        rules = [
            (
                "auto-renew setup call",
                "Offer an auto-renew setup call and a 7 day grace extension."
            )
        ]

    elif band == "High" and tenure >= 12:

        rules = [
            (
                "loyalty discount of 15 percent",
                "Offer a loyalty discount of 15 percent on the next three recharges."
            )
        ]

    elif band == "High":

        rules = [
            (
                "free add-on pack for 2 months",
                "Offer a free add-on pack for 2 months."
            )
        ]

    else:

        rules = [
            (
                "made only to subscribers whose churn risk band is High",
                "No retention offer applies; keep monitoring the account."
            )
        ]

    action = "No supporting policy found in the retrieved context."

    source = "none"

    for phrase, text in rules:

        found_source = find(phrase)

        if found_source:
            action = text
            source = found_source

    return _json.dumps({
        "subscriber_id": facts.get("subscriber_id"),
        "risk_band": band,
        "recommended_action": action,
        "policy_source": source
    })


# --------------------------------------------------
# GENERIC CHAT
# --------------------------------------------------

def _generic(msgs):

    last = msgs[-1]["content"]

    if re.search(r"what is my name", last, re.I):

        for message in msgs[:-1]:

            hit = re.search(
                r"my name is (\w+)",
                message["content"],
                re.I
            )

            if hit:
                return f"Your name is {hit.group(1)}."

        return "I do not know your name."

    return (
        "I am a mock assistant. I can classify tickets, "
        "extract ticket fields, answer policy questions "
        "and write retention briefs."
    )


# --------------------------------------------------
# ROUTE REQUEST TO THE CORRECT FEATURE
# --------------------------------------------------

def _behave(msgs):

    system = (
        msgs[0]["content"]
        if msgs and msgs[0]["role"] == "system"
        else ""
    )

    user = next(
        (
            message["content"]
            for message in reversed(msgs)
            if message["role"] == "user"
        ),
        ""
    )

    if "TICKET CLASSIFIER" in system:
        return _classify(system, user)

    if "TICKET EXTRACTOR" in system:
        return _extract(msgs)

    if "POLICY ASSISTANT" in system:
        return _policy(system, user)

    if "RETENTION BRIEF" in system:
        return _brief(user)

    return _generic(msgs)


# --------------------------------------------------
# MOCK API REQUEST
# --------------------------------------------------

def post(url, headers=None, json=None, timeout=None):
    """
    Same call shape as requests.post().

    Example:
        post(URL, headers=..., json=..., timeout=...)
    """

    _state["calls"] += 1

    if url != URL:
        return Response(
            404,
            {"error": {"message": "Not Found"}}
        )

    auth = (headers or {}).get(
        "Authorization",
        ""
    )

    if (
        not auth.startswith("Bearer ")
        or len(auth) <= len("Bearer ")
    ):
        return Response(
            401,
            {
                "error": {
                    "message": "Missing or invalid Authorization header"
                }
            }
        )

    if (
        not isinstance(json, dict)
        or "model" not in json
        or not json.get("messages")
    ):
        return Response(
            400,
            {
                "error": {
                    "message": "Request needs 'model' and a non-empty 'messages' list"
                }
            }
        )

    # Every ninth call is rate limited.
    if _state["calls"] % 9 == 0:
        return Response(
            429,
            {"error": {"message": "Rate limit exceeded"}}
        )

    content = _behave(json["messages"])

    finish = "stop"

    cap = json.get("max_tokens")

    if cap is not None and est_tokens(content) > cap:

        content = " ".join(
            content.split()[:max(1, int(cap / 1.3))]
        )

        finish = "length"

    return Response(
        200,
        {
            "model": json["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content
                    },
                    "finish_reason": finish
                }
            ],
            "usage": {
                "prompt_tokens": sum(
                    est_tokens(message["content"])
                    for message in json["messages"]
                ),
                "completion_tokens": est_tokens(content)
            }
        }
    )
