from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from mem_agent.config import Settings, DEFAULT_SETTINGS


@dataclass
class Mem0Hit:
    id: str
    memory: str
    score: Optional[float] = None
    created_at: Optional[datetime] = None
    categories: list[str] = None  # type: ignore
    metadata: dict[str, Any] = None  # type: ignore


class Mem0Backend:
    """Thin wrapper around Mem0 OSS `Memory`.

    This wrapper hides minor API differences across mem0ai versions and provides
    a single place to:
    - initialize Mem0 with custom extraction/update prompts
    - enforce thread-safety for background consolidation
    """

    def __init__(self, settings: Settings = DEFAULT_SETTINGS):
        self.settings = settings
        self._lock = threading.Lock()

        try:
            from mem0 import Memory  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "mem0ai is not installed. Install it with: pip install mem0ai"
            ) from e

        # Load from config file if specified
        if settings.mem0_config_file:
            cfg_path = os.path.expanduser(settings.mem0_config_file)
            self.memory = Memory.from_config_file(cfg_path)
            return

        from memory.mem0_prompts import MEM0_FACT_EXTRACTION_PROMPT, CUSTOM_UPDATE_MEMORY_PROMPT

        config: dict[str, Any] = {
            "llm": {
                "provider": "openai",
                "config": {
                    "model": settings.mem0_llm_model,
                    "temperature": 0.2,
                    "max_tokens": 2000,
                },
            },
            "embedder": {
                "provider": "openai",
                "config": {"model": settings.mem0_embedding_model},
            },
            "custom_fact_extraction_prompt": MEM0_FACT_EXTRACTION_PROMPT,
            "custom_update_memory_prompt": CUSTOM_UPDATE_MEMORY_PROMPT,
            "version": settings.mem0_version,
        }

        # Add base_url if specified
        if settings.openai_base_url:
            config["llm"]["config"]["openai_base_url"] = settings.openai_base_url
            config["embedder"]["config"]["openai_base_url"] = settings.openai_base_url

        # Mem0 has changed the kw name for config across versions; try common variants.
        ctor = getattr(Memory, "from_config", None)
        if ctor is not None:
            try:
                self.memory = ctor(config_dict=config)
            except TypeError:
                self.memory = ctor(config)
            return

        # Fallback to default constructor
        self.memory = Memory()

    def add(self, *, messages: Any, user_id: str, metadata: Optional[dict[str, Any]] = None, enable_graph: bool = False, infer: bool = True) -> Any:
        """Add a conversation chunk.

        For OSS, `user_id` is commonly a top-level parameter. Some versions also
        accept `metadata`, `infer`, and `enable_graph`.

        :param infer: If True, Mem0 calls its LLM to extract facts from messages.
                      If False, messages are stored directly as-is (for pre-extracted facts).
        """

        with self._lock:
            kwargs: dict[str, Any] = {"user_id": user_id}
            if metadata:
                kwargs["metadata"] = metadata
            kwargs["infer"] = infer
            if enable_graph:
                kwargs["enable_graph"] = True

            try:
                return self.memory.add(messages, **kwargs)
            except TypeError:
                # Some versions prefer keyword messages=...
                return self.memory.add(messages=messages, **kwargs)

    def search_by_memory_type(self, *, query: str, user_id: str, limit: int, memory_type: str) -> list[Mem0Hit]:
        """Search memories by type using metadata filter + prefix fallback.

        First attempts to filter by metadata.memory_type (set during consolidation).
        Then applies a client-side prefix check as a safety net.

        Args:
            query: Search query text
            user_id: User identifier
            limit: Max number of results
            memory_type: "core" or "semantic"
        """
        # Try metadata-based filter first
        try:
            hits = self.search(
                query=query, user_id=user_id, limit=limit * 2,
                filters={"metadata": {"memory_type": memory_type}},
            )
            if hits:
                return hits[:limit]
        except Exception:
            pass  # Fall back to prefix-based filtering

        # Prefix-based fallback
        all_results = self.search(query=query, user_id=user_id, limit=limit * 3)

        prefix_map = {
            "core": ["CORE_TRAIT:", "CORE_PRACTICE_PREF:", "CORE_CONVERSATION_PREF:",
                      "MINDFULNESS_STRESS_PATTERN:", "MINDFULNESS_STRESS_SOURCE:",
                      "MINDFULNESS_PRACTICE_OBSTACLE:", "MINDFULNESS_SCORE:"],
            "semantic": ["SEMANTIC_STORY:"],
        }

        prefixes = prefix_map.get(memory_type, [])
        if not prefixes:
            return all_results[:limit]

        filtered = [
            hit for hit in all_results
            if any(hit.memory.startswith(prefix) for prefix in prefixes)
        ]

        return filtered[:limit]

    def search(self, *, query: str, user_id: str, limit: int, filters: Optional[dict[str, Any]] = None) -> list[Mem0Hit]:
        with self._lock:
            try:
                kwargs = {"user_id": user_id, "limit": limit}
                if filters:
                    # Merge filters with user_id
                    filters["user_id"] = user_id
                    kwargs = {"filters": filters, "limit": limit}
                raw = self.memory.search(query, **kwargs)
            except TypeError:
                # Older docs used filters={"user_id": ...}
                base_filters = {"user_id": user_id}
                if filters:
                    base_filters.update(filters)
                raw = self.memory.search(query, filters=base_filters, limit=limit)

        results = (raw or {}).get("results", raw)  # some versions may return list directly
        hits: list[Mem0Hit] = []
        if not results:
            return hits

        for r in results:
            try:
                mid = r.get("id") or r.get("memory_id")
                text = r.get("memory") or r.get("text") or ""
                score = r.get("score")
                created_at = r.get("created_at") or r.get("createdAt")
                dt = None
                if isinstance(created_at, str):
                    try:
                        dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                    except Exception:
                        dt = None
                cats = r.get("categories") or []
                meta = r.get("metadata") or {}
                if mid and text:
                    hits.append(Mem0Hit(id=str(mid), memory=str(text), score=score, created_at=dt, categories=list(cats), metadata=dict(meta)))
            except Exception:
                continue
        return hits

    def get_all(self, *, user_id: str, limit: int = 200) -> list[Mem0Hit]:
        with self._lock:
            # OSS get_all usually supports user_id=... and limit=...
            try:
                raw = self.memory.get_all(user_id=user_id, limit=limit)
            except TypeError:
                # Platform-like signature
                raw = self.memory.get_all(filters={"user_id": user_id}, limit=limit)

        results = (raw or {}).get("results", raw)
        hits: list[Mem0Hit] = []
        if not results:
            return hits
        for r in results:
            mid = r.get("id") or r.get("memory_id")
            text = r.get("memory") or r.get("text") or ""
            created_at = r.get("created_at") or r.get("createdAt")
            dt = None
            if isinstance(created_at, str):
                try:
                    dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                except Exception:
                    dt = None
            cats = r.get("categories") or []
            meta = r.get("metadata") or {}
            if mid and text:
                hits.append(Mem0Hit(id=str(mid), memory=str(text), created_at=dt, categories=list(cats), metadata=dict(meta)))
        return hits

    def update(self, *, memory_id: str, text: str, metadata: Optional[dict[str, Any]] = None) -> Any:
        with self._lock:
            try:
                return self.memory.update(memory_id=memory_id, data=text)
            except TypeError:
                try:
                    return self.memory.update(memory_id=memory_id, text=text)
                except TypeError:
                    return self.memory.update(memory_id=memory_id, content=text)

    def delete(self, *, memory_id: str) -> Any:
        with self._lock:
            return self.memory.delete(memory_id=memory_id)

    def delete_all(self, *, user_id: str) -> None:
        """Best-effort wipe for a user.

        OSS versions vary; if delete_all isn't available, fall back to listing
        and deleting IDs.
        """

        with self._lock:
            delete_all = getattr(self.memory, "delete_all", None)
            if delete_all is not None:
                try:
                    delete_all(user_id=user_id)
                    return
                except TypeError:
                    try:
                        delete_all(filters={"user_id": user_id})
                        return
                    except Exception:
                        pass

        # fallback path
        hits = self.get_all(user_id=user_id, limit=1000)
        for h in hits:
            try:
                self.delete(memory_id=h.id)
            except Exception:
                continue
