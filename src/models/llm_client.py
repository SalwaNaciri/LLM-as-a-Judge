"""Unified client for calling language models through LiteLLM."""

from dataclasses import dataclass
from time import perf_counter
from typing import Any

from dotenv import load_dotenv
from litellm import completion, completion_cost
from litellm.exceptions import ModelNotMappedError

load_dotenv()


class LLMClientError(Exception):
    """Raised when a language model request fails."""


@dataclass
class LLMResponse:
    """Normalized response returned by an LLM."""

    model: str
    content: str
    latency_seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None


class LLMClient:
    """Common interface for calling different LLM providers."""

    def generate(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
        timeout: float = 60.0,
        num_retries: int = 2,
        **kwargs: Any,
    ) -> LLMResponse:
        """Send a request and return a normalized response."""

        if not model or not model.strip():
            raise ValueError("The model name must not be empty.")

        if not messages:
            raise ValueError("Messages must not be empty.")

        request_params = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "timeout": timeout,
            "num_retries": num_retries,
            **kwargs,
        }

        # Do not send temperature when its value is None.
        if temperature is None:
            request_params.pop("temperature", None)

        if max_tokens is not None:
            request_params["max_tokens"] = max_tokens

        start_time = perf_counter()

        try:
            response = completion(**request_params)
        except Exception as exc:
            raise LLMClientError(
                f"Request to model '{model}' failed: {exc}"
            ) from exc

        latency = perf_counter() - start_time

        # Extract generated content.
        try:
            content = response.choices[0].message.content

            if content is None:
                content = ""

        except (AttributeError, IndexError, TypeError) as exc:
            raise LLMClientError(
                "The model returned an invalid response."
            ) from exc

        # Extract token usage.
        usage = getattr(response, "usage", None)

        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        total_tokens = getattr(usage, "total_tokens", None)

        # Estimate API cost.
        # Cost estimation is optional and must not block generation.
        cost = None

        try:
            cost = completion_cost(completion_response=response)
        except (ModelNotMappedError, ValueError, KeyError, TypeError, RuntimeError):
            cost = None

        return LLMResponse(
            model=model,
            content=str(content),
            latency_seconds=latency,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost_usd=cost,
        )
