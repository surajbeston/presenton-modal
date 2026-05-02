from __future__ import annotations

import os

from openai import OpenAI


def main() -> None:
    base_url = os.environ["MODAL_BASE_URL"].rstrip("/")
    model = os.getenv("SERVED_MODEL_NAME", "llm")

    client = OpenAI(
        base_url=f"{base_url}/v1",
        api_key=os.getenv("OPENAI_API_KEY", "dummy"),
    )

    stream = client.chat.completions.create(
        model=model,
        stream=True,
        messages=[
            {
                "role": "system",
                "content": "You answer directly and briefly.",
            },
            {
                "role": "user",
                "content": "Explain what singular value decomposition is in simple terms.",
            },
        ],
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    )

    for chunk in stream:
        delta = chunk.choices[0].delta
        text = delta.content or getattr(delta, "reasoning", None)
        if text:
            print(text, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
