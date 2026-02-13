from __future__ import annotations

import json
from typing import Any, Optional, Type, TypeVar

from pydantic import BaseModel

from mem_agent.config import Settings, DEFAULT_SETTINGS


T = TypeVar("T", bound=BaseModel)


class OpenAIClient:
    """Thin wrapper around the OpenAI Python SDK.

    - Prefers the Responses API for generation.
    - Offers a structured output helper (`parse_structured`) using the SDK's
      Pydantic integration when available.
    """

    def __init__(self, settings: Settings = DEFAULT_SETTINGS):
        self.settings = settings
        if not settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Set it in your environment or .env file."
            )

        # Lazy import to keep this project importable for offline tests.
        from openai import OpenAI  # type: ignore

        kwargs: dict[str, Any] = {"api_key": settings.openai_api_key}
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        self.client = OpenAI(**kwargs)

    def generate_text(
        self,
        *,
        model: str,
        instructions: Optional[str],
        messages: list[dict[str, str]],
        reasoning_effort: str | None = None,
    ) -> str:
        """Generate a single assistant message from role/content messages."""

        # Prefer Responses API
        try:
            args: dict[str, Any] = {"model": model, "input": messages}
            if instructions:
                args["instructions"] = instructions
            if reasoning_effort:
                args["reasoning"] = {"effort": reasoning_effort}
            response = self.client.responses.create(**args)
            text = getattr(response, "output_text", None)
            if text:
                return text

            # Fallback if output_text helper isn't present
            out = []
            for item in getattr(response, "output", []) or []:
                if item.get("type") == "message":
                    for c in item.get("content", []) or []:
                        if c.get("type") == "output_text":
                            out.append(c.get("text", ""))
            return "".join(out).strip()
        except Exception:
            # Fallback to Chat Completions
            completion = self.client.chat.completions.create(model=model, messages=messages)
            return (completion.choices[0].message.content or "").strip()

    def parse_structured(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        response_model: Type[T],
    ) -> T:
        """Return a parsed structured output.

        Preferred path: client.responses.parse(..., text_format=<PydanticModel>).
        Fallback path: ask for JSON and validate with Pydantic.
        """

        # Preferred: SDK parse helper (Structured Outputs).
        try:
            parse_fn = getattr(self.client.responses, "parse", None)
            if parse_fn is not None:
                resp = parse_fn(model=model, input=messages, text_format=response_model)
                parsed = getattr(resp, "output_parsed", None)
                if parsed is not None:
                    return parsed
        except Exception:
            pass

        # Fallback: JSON mode + Pydantic validation.
        json_only_prompt = (
            "You must respond with JSON only, no markdown, no extra text. "
            "Your JSON must conform to the schema implied by the keys and types described in the instruction."
        )
        augmented = [{"role": "system", "content": json_only_prompt}] + messages
        text = self.generate_text(model=model, instructions=None, messages=augmented)

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # Last-resort: attempt to extract the first JSON object
            start = text.find("{")
            end = text.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise
            data = json.loads(text[start : end + 1])

        return response_model.model_validate(data)

    # NOTE: In the mem0-based version of this demo, embeddings are handled by mem0.
