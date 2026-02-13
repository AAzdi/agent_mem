from __future__ import annotations

import re

from agent.responder import AgentTurn


class NaiveResponder:
    """Offline responder for debugging the memory layer.

    - No OpenAI calls
    - Echoes retrieved memory context in a compact way so you can verify retrieval
    """

    def respond(self, *, instructions: str, memory_context: str, history: list[dict[str, str]], user_message: str) -> AgentTurn:
        # Do not strictly follow instructions; this is a test stub.
        lower = user_message.lower()
        if "焦虑" in user_message or "紧张" in user_message or "anxiety" in lower:
            reply = (
                "我先给你一个 60 秒的快速练习：\n"
                "1) 把注意力放到呼吸上，数 6 次呼气（呼气稍长）。\n"
                "2) 识别此刻情绪并命名：‘我注意到焦虑感’。\n"
                "3) 问自己：我现在能做的最小一步是什么？\n"
            )
        elif "练习" in user_message or "冥想" in user_message:
            reply = (
                "建议做一个 2 分钟的正念呼吸：\n"
                "- 30 秒：调整坐姿，放松肩颈\n"
                "- 60 秒：跟随呼吸起伏\n"
                "- 30 秒：扫描身体紧绷处并放松\n"
            )
        else:
            reply = "我听到了。你现在最想解决的具体困难是什么？（例如：注意力、睡眠、情绪、时间安排）"

        # For debugging, attach a short retrieval snippet.
        dbg = "\n\n---\n[debug: memory_context]\n" + (memory_context[:800] if memory_context else "(empty)")
        return AgentTurn(assistant_reply=reply + dbg, reasoning_summary="naive responder")
