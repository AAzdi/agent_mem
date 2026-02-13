from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Settings:
    """Runtime configuration.

    Override via environment variables where provided.
    """

    # OpenAI
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_base_url: str | None = os.getenv("OPENAI_BASE_URL", "http://4.155.72.80:10189")

    # Models (pin snapshots in production if you care about determinism)
    chat_model: str = os.getenv("CHAT_MODEL", "gpt-5")

    # Mem0 (OSS) configuration
    # If MEM0_CONFIG_FILE is set, the agent will load Mem0 via Memory.from_config_file(...)
    mem0_config_file: str | None = os.getenv("MEM0_CONFIG_FILE")
    mem0_llm_model: str = os.getenv("MEM0_LLM_MODEL", os.getenv("MEMORY_MODEL", "gpt-4.1-nano-2025-04-14"))
    mem0_embedding_model: str = os.getenv("MEM0_EMBEDDING_MODEL", "text-embedding-3-small")
    mem0_version: str = os.getenv("MEM0_VERSION", "v1.1")
    mem0_top_k: int = int(os.getenv("MEM0_TOP_K", "8"))
    mem0_core_top_k: int = int(os.getenv("MEM0_CORE_TOP_K", "12"))
    mem0_enable_graph: bool = os.getenv("MEM0_ENABLE_GRAPH", "0") == "1"

    # Storage
    data_dir: str = os.getenv("DATA_DIR", os.path.expanduser("~/.mem_agent_demo"))
    sqlite_path: str = os.getenv("SQLITE_PATH", os.path.expanduser("~/.mem_agent_demo/memory.db"))

    # Working memory
    working_memory_max_turns: int = int(os.getenv("WORKING_MEMORY_MAX_TURNS", "10"))

    # Consolidation
    consolidate_every_n_user_turns: int = int(os.getenv("CONSOLIDATE_EVERY", "10"))

    # Dev/test
    debug: bool = os.getenv("DEBUG", "0") == "1"
    verbose: bool = os.getenv("VERBOSE", "0") == "1"  # Print retrieved memories and context


DEFAULT_SETTINGS = Settings()
