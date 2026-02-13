from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from mem_agent.config import Settings, DEFAULT_SETTINGS
from mem_agent.openai_client import OpenAIClient


class AgentTurn(BaseModel):
    assistant_reply: str = Field(..., description="给用户看的自然语言回答")
    reasoning_summary: str = Field(..., description="不包含思维链的简短依据/决策摘要，用于工作记忆")


_STRUCTURED_TURN_SYSTEM = """
你将输出一个 JSON 对象，包含两个字符串字段：
- assistant_reply: 给用户的最终回复
- reasoning_summary: 你做出回复的简短依据摘要（不得包含推理步骤、不得包含思维链）

不要包含任何其他字段或文字。
""".strip()


class OpenAIResponder:
    def __init__(self, settings: Settings = DEFAULT_SETTINGS, client: Optional[OpenAIClient] = None):
        self.settings = settings
        self.client = client or OpenAIClient(settings)

    def respond(
        self,
        *,
        instructions: str,
        memory_context: str,
        history: list[dict[str, str]],
        user_message: str,
    ) -> AgentTurn:
        # Messages: system memory context + history + current user
        messages = [{"role": "system", "content": instructions}]
        if memory_context:
            messages.append({"role": "system", "content": memory_context})
        messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        # Try structured output to also capture a reasoning summary.
        try:
            parsed = self.client.parse_structured(
                model=self.settings.chat_model,
                messages=[{"role": "system", "content": _STRUCTURED_TURN_SYSTEM}] + messages,
                response_model=AgentTurn,
            )
            return parsed
        except Exception:
            # Fallback: normal generation (no reasoning summary)
            text = self.client.generate_text(
                model=self.settings.chat_model,
                instructions=instructions,
                messages=messages,
                reasoning_effort=None,
            )
            return AgentTurn(assistant_reply=text, reasoning_summary="")
