"""Adaptateur litellm pour le juge LLM.

Cette classe branche un vrai modèle (via litellm) sur l'interface JudgeClient
utilisée par l'évaluateur. litellm est importé paresseusement : les tests
peuvent injecter une fonction de completion factice sans aucun appel réseau.
"""

import os
from collections.abc import Callable
from typing import Any

from dotenv import load_dotenv

from .evaluator import JudgeClient

# Charge .env une seule fois à l'import ; on ne lit jamais son contenu à la main.
load_dotenv()

DEFAULT_TIMEOUT = 60
DEFAULT_NUM_RETRIES = 2


class LiteLLMJudgeClient(JudgeClient):
    """Client de modèle juge basé sur litellm.

    Le modèle est fourni explicitement ou lu dans la variable d'environnement
    JUDGE_MODEL. La fonction de completion peut être injectée pour les tests.
    """

    def __init__(
        self,
        model: str | None = None,
        completion_fn: Callable[..., Any] | None = None,
        timeout: int = DEFAULT_TIMEOUT,
        num_retries: int = DEFAULT_NUM_RETRIES,
    ) -> None:
        self.model = model or os.getenv("JUDGE_MODEL")
        if not self.model:
            raise ValueError(
                "Aucun modèle juge configuré : définis JUDGE_MODEL dans l'environnement "
                "ou passe model=... au constructeur."
            )

        self.completion_fn = completion_fn
        self.timeout = timeout
        self.num_retries = num_retries
        self.reasoning_effort = os.getenv("JUDGE_REASONING_EFFORT") or None
        self.json_mode = (os.getenv("JUDGE_JSON_MODE") or "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.last_usage: dict[str, int] | None = None

    def complete(self, prompt: str, **params: Any) -> str:
        """Envoie le prompt au modèle juge et retourne le texte de la réponse."""
        # Import paresseux : inutile (et impossible) si une fonction est injectée.
        if self.completion_fn is not None:
            completion = self.completion_fn
        else:
            import litellm

            completion = litellm.completion

        self.last_usage = None
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": params.get("temperature"),
            "max_tokens": params.get("max_tokens"),
            "timeout": self.timeout,
            "num_retries": self.num_retries,
        }
        if self.reasoning_effort:
            request["reasoning_effort"] = self.reasoning_effort
        if self.json_mode:
            request["response_format"] = {"type": "json_object"}

        response = completion(**request)

        usage = getattr(response, "usage", None)
        if usage is not None:
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            completion_tokens = getattr(usage, "completion_tokens", None)
            total_tokens = getattr(usage, "total_tokens", None)

            if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
                total_tokens = prompt_tokens + completion_tokens

            if prompt_tokens is not None or completion_tokens is not None:
                self.last_usage = {
                    "input_tokens": prompt_tokens,
                    "output_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                }

        return response.choices[0].message.content


__all__ = ["LiteLLMJudgeClient"]
