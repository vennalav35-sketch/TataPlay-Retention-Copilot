
import mock_llm


MODEL = "mock-policy-assistant"
MAX_RETRIES = 2


def call_llm(system_prompt, user_prompt, max_tokens=300):
    """
    Call the offline mock LLM with automatic rate-limit retry.
    """

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens
    }

    headers = {
        "Authorization": "Bearer local-mock-token",
        "Content-Type": "application/json"
    }

    for attempt in range(MAX_RETRIES + 1):

        response = mock_llm.post(
            mock_llm.URL,
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]

        if response.status_code == 429 and attempt < MAX_RETRIES:
            continue

        raise RuntimeError(
            f"Mock LLM error {response.status_code}: {response.text}"
        )

    raise RuntimeError("Mock LLM failed after retries.")
