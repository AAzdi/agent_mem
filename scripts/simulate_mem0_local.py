from __future__ import annotations

import os
import time
import json

from dotenv import load_dotenv

from agent.agent import MindfulnessAgent
from mem_agent.config import Settings


def main() -> None:
    """Run a small deterministic conversation to validate Mem0 extraction/retrieval.

    This script is the replacement for the old "offline" simulation.
    Mem0 OSS performs fact extraction with an LLM, so you need credentials
    (OpenAI by default) or a Mem0 config pointing to a local provider.
    """

    load_dotenv()

    settings = Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_base_url=os.getenv("OPENAI_BASE_URL"),
        chat_model=os.getenv("CHAT_MODEL", "gpt-5"),
        mem0_config_file=os.getenv("MEM0_CONFIG_FILE"),
        mem0_llm_model=os.getenv("MEM0_LLM_MODEL", os.getenv("MEMORY_MODEL", "gpt-4.1-nano-2025-04-14")),
        mem0_embedding_model=os.getenv("MEM0_EMBEDDING_MODEL", "text-embedding-3-small"),
        mem0_version=os.getenv("MEM0_VERSION", "v1.1"),
        mem0_top_k=int(os.getenv("MEM0_TOP_K", "8")),
        mem0_core_top_k=int(os.getenv("MEM0_CORE_TOP_K", "12")),
        mem0_enable_graph=os.getenv("MEM0_ENABLE_GRAPH", "0") == "1",
        data_dir=os.getenv("DATA_DIR", os.path.expanduser("~/.mem_agent_demo")),
        sqlite_path=os.getenv("SQLITE_PATH", os.path.expanduser("~/.mem_agent_demo/memory.db")),
        working_memory_max_turns=int(os.getenv("WORKING_MEMORY_MAX_TURNS", "10")),
        consolidate_every_n_user_turns=int(os.getenv("CONSOLIDATE_EVERY", "10")),
        debug=True,
    )

    agent = MindfulnessAgent(settings=settings, responder=os.getenv("RESPONDER", "naive"))
    user_id = os.getenv("USER_ID", "mem0_test_user")
    agent.memory.reset_user(user_id)

    convo = [
        "你好，我最近每周一上午都会很焦虑。",
        "压力主要来自工作截止日期。",
        "我想做碎片化练习，晚上10点后比较有时间。",
        "我练习时很难集中注意力。",
        "能不能给我一个2分钟的练习？",
    ]

    for m in convo:
        print("\nYou>", m)
        print("\nAgent>", agent.chat(user_id, m))
        time.sleep(0.2)

    print("\n---\nFinal memory dump:")
    print(json.dumps(agent.debug_dump(user_id), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
