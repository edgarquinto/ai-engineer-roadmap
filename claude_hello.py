import os

from anthropic import Anthropic
from dotenv import load_dotenv


def ask_claude(prompt: str, model: str = "claude-sonnet-5-5") -> str:
    load_dotenv()
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY not found. Add it to your .env file before running."
        )

    client = Anthropic(api_key=api_key)
    message = client.messages.create(
        model=model,
        max_tokens=300,
        messages=[
            {"role": "user", "content": prompt},
        ],
    )

    text_blocks = [
        block.text
        for block in message.content
        if getattr(block, "type", None) == "text"
    ]
    return "\n".join(text_blocks)


if __name__ == "__main__":
    reply = ask_claude(
        "Give me 3 concise bullet points on validating simulation inputs before running a solver."
    )
    print(reply)
