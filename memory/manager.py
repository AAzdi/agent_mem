from __future__ import annotations

from datetime import datetime

from mem_agent.config import Settings, DEFAULT_SETTINGS
from memory.schemas import ChatMessage, ReasoningSummary, RetrievedMemory
from memory.working_store_sqlite import SQLiteWorkingStore
from memory.mem0_backend import Mem0Backend
from memory.mem0_parser import parse_hits_to_views


class MemoryManager:
    """High-level memory API used by the Agent.

    - Working memory (last N raw turns + reasoning summaries) is stored locally in SQLite.
    - Long-term memory (core/episodic/semantic/graph) is handled by Mem0 OSS.
    """

    def __init__(
        self,
        *,
        working_store: SQLiteWorkingStore,
        mem0: Mem0Backend,
        settings: Settings = DEFAULT_SETTINGS,
    ):
        self.settings = settings
        self.working_store = working_store
        self.mem0 = mem0

    def retrieve(self, user_id: str, query: str, verbose_override: bool = None) -> RetrievedMemory:
        """Retrieve memories for a user query.
        
        Args:
            user_id: User identifier
            query: Search query
            verbose_override: If set, override the settings.verbose for this call
        """
        wm = self.working_store.get_working(user_id)

        # Working memory: last N turns (user+assistant pairs) => last 2N messages
        max_msgs = self.settings.working_memory_max_turns * 2
        working_msgs = wm.messages[-max_msgs:]

        # Mem0 retrieval: query-relevant + a generic "core" query to ensure profile is present.
        hits = self.mem0.search(query=query, user_id=user_id, limit=self.settings.mem0_top_k)
        core_hits = self.mem0.search(
            query="用户性格特征 正念心理画像 用户偏好 练习记录 个人经历",
            user_id=user_id,
            limit=self.settings.mem0_core_top_k,
        )

        # Dedupe by id, preserve order
        seen = set()
        combined = []
        for h in (hits + core_hits):
            if h.id in seen:
                continue
            seen.add(h.id)
            combined.append(h)

        parsed = parse_hits_to_views(user_id=user_id, hits=combined)

        # Verbose logging: print retrieved memories
        should_print = verbose_override if verbose_override is not None else self.settings.verbose
        if should_print:
            print("\n" + "="*80)
            query_info = f"[VERBOSE] Retrieved {len(combined)} memories for query: '{query[:50]}...'"
            if query == "memory dump":
                query_info += " (triggered by :dump command)"
            print(query_info)
            print("="*80)
            for i, hit in enumerate(combined, 1):
                score_str = f"{hit.score:.4f}" if hit.score is not None else "N/A"
                memory_preview = hit.memory[:100] + "..." if len(hit.memory) > 100 else hit.memory
                print(f"\n[{i}] ID: {hit.id}")
                print(f"    Score: {score_str}")
                print(f"    Memory: {memory_preview}")
                if hit.categories:
                    print(f"    Categories: {', '.join(hit.categories)}")
                if hit.metadata:
                    print(f"    Metadata: {hit.metadata}")
            print("\n" + "="*80 + "\n")

        return RetrievedMemory(
            core=parsed.core,
            working_messages=working_msgs,
            episodic=parsed.episodic,
            semantic=parsed.semantic,
            triples=parsed.triples,
        )

    def add_working_message(self, user_id: str, role: str, content: str) -> None:
        wm = self.working_store.get_working(user_id)
        wm.messages.append(ChatMessage(role=role, content=content, ts=datetime.utcnow()))

        # Trim to last 2N messages (N user-assistant turns)
        max_msgs = self.settings.working_memory_max_turns * 2
        if len(wm.messages) > max_msgs:
            wm.messages = wm.messages[-max_msgs:]

        wm.updated_at = datetime.utcnow()
        self.working_store.upsert_working(wm)

    def add_reasoning_summary(self, user_id: str, summary: str) -> None:
        wm = self.working_store.get_working(user_id)
        wm.reasoning_summaries.append(ReasoningSummary(summary=summary, ts=datetime.utcnow()))
        if len(wm.reasoning_summaries) > self.settings.working_memory_max_turns:
            wm.reasoning_summaries = wm.reasoning_summaries[-self.settings.working_memory_max_turns :]
        wm.updated_at = datetime.utcnow()
        self.working_store.upsert_working(wm)

    def get_working(self, user_id: str):
        return self.working_store.get_working(user_id)

    def retrieve_by_type(self, user_id: str, query: str, memory_type: str, limit: int = 5) -> list:
        """Retrieve memories filtered by type (core/semantic).
        
        Uses the Mem0Backend's search_by_memory_type which checks
        metadata.memory_type first, then falls back to prefix filtering.
        
        Args:
            user_id: User identifier
            query: Search query
            memory_type: "core" or "semantic"
            limit: Maximum results
        """
        return self.mem0.search_by_memory_type(
            query=query, user_id=user_id, limit=limit, memory_type=memory_type,
        )

    def reset_user(self, user_id: str) -> None:
        self.working_store.reset_user(user_id)
        self.mem0.delete_all(user_id=user_id)