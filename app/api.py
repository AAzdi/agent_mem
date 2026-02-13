from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agent.agent import MindfulnessAgent
from mem_agent.config import DEFAULT_SETTINGS, Settings


class ChatRequest(BaseModel):
    user_id: str
    message: str


class ChatResponse(BaseModel):
    user_id: str
    reply: str


app = FastAPI(title="mem_agent_demo")

_responder_mode = os.getenv("RESPONDER", "openai")
_agent = MindfulnessAgent(settings=DEFAULT_SETTINGS, responder=_responder_mode)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        reply = _agent.chat(req.user_id, req.message)
        return ChatResponse(user_id=req.user_id, reply=reply)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/memory/{user_id}")
def memory_dump(user_id: str):
    return _agent.debug_dump(user_id)


@app.post("/memory/{user_id}/reset")
def reset_user(user_id: str):
    _agent.memory.reset_user(user_id)
    return {"ok": True}


@app.delete("/memory/{user_id}/mem/{memory_id}")
def delete_memory(user_id: str, memory_id: str):
    # mem0 memory ids look like "mem_..."; we keep user_id in the path for testing.
    _agent.mem0.delete(memory_id=memory_id)
    return {"ok": True}


# Backwards-compatible aliases (semantic/episodic/triple) that now accept mem0 IDs.
@app.delete("/memory/{user_id}/semantic/{memory_id}")
def delete_semantic_alias(user_id: str, memory_id: str):
    _agent.mem0.delete(memory_id=memory_id)
    return {"ok": True}


@app.delete("/memory/{user_id}/episodic/{memory_id}")
def delete_episodic_alias(user_id: str, memory_id: str):
    _agent.mem0.delete(memory_id=memory_id)
    return {"ok": True}


@app.delete("/memory/{user_id}/triple/{memory_id}")
def delete_triple_alias(user_id: str, memory_id: str):
    _agent.mem0.delete(memory_id=memory_id)
    return {"ok": True}
