"""Live connectivity test for the three candidate LLM APIs."""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from src.models.candidate_models import list_candidate_models
from src.models.llm_client import LLMClient, LLMClientError


def main():
    """Test live connectivity with the candidate providers."""

    load_dotenv(PROJECT_ROOT / ".env")
    client = LLMClient()

    messages = [
        {
            "role": "user",
            "content": "Reply with only the word OK.",
        }
    ]

    print("\n=== LIVE API CONNECTIVITY TEST ===\n")

    for config in list_candidate_models():
        if config.provider == "sambanova":
            print(f"{config.name}: SKIPPED (previous HTTP 402)")
            continue

        if not os.getenv(config.api_key_env):
            print(f"{config.name}: KEY MISSING")
            continue

        try:
            response = client.generate(
                model=config.model_id,
                messages=messages,
                temperature=config.temperature,
                max_tokens=64,
            )

            if response.content.strip():
                print(f"\n{config.name}: SUCCESS")
                print(f"Response: {response.content.strip()}")
                print(f"Latency: {response.latency_seconds:.2f}s")
                print(f"Prompt tokens: {response.prompt_tokens}")
                print(f"Completion tokens: {response.completion_tokens}")
                print(f"Total tokens: {response.total_tokens}")
                print(f"Cost: {response.cost_usd}")
            else:
                print(f"{config.name}: EMPTY RESPONSE")

        except LLMClientError as exc:
            cause = exc.__cause__

            if cause is not None:
                status = getattr(cause, "status_code", None)
                print(
                    f"{config.name}: FAILED "
                    f"(cause={type(cause).__name__}, status={status})"
                )
            else:
                print(f"{config.name}: FAILED ({type(exc).__name__})")

    print("\n=== TEST FINISHED ===")


if __name__ == "__main__":
    main()