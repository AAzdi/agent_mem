from __future__ import annotations

import json
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from typing import Dict, Optional, Protocol

from agent.prompts import AGENT_INSTRUCTIONS, MEMORY_CONTEXT_HEADER
from agent.responder import OpenAIResponder, AgentTurn
from agent.naive_responder import NaiveResponder
from mem_agent.config import Settings, DEFAULT_SETTINGS
from mem_agent.openai_client import OpenAIClient
from memory.manager import MemoryManager
from memory.working_store_sqlite import SQLiteWorkingStore
from memory.mem0_backend import Mem0Backend
from memory.mem0_prompts import CUSTOM_FACT_EXTRACTION_PROMPT


class ResponderProto(Protocol):
    def respond(self, *, instructions: str, memory_context: str, history: list[dict[str, str]], user_message: str) -> AgentTurn:
        ...


class MindfulnessAgent:
    """Memory-augmented mindfulness coach.

    Flow per user turn:
    1) Retrieve long-term memory via vector + graph search
    2) Inject retrieved memory into system context
    3) Provide last N raw turns as conversation history
    4) Generate response
    5) Update working memory
    6) Every N turns, run consolidation (async) to update core/episodic/semantic/graph memories
    """

    def __init__(
        self,
        settings: Settings = DEFAULT_SETTINGS,
        *,
        working_store: Optional[SQLiteWorkingStore] = None,
        responder: str = "openai",  # or "naive"
    ):
        self.settings = settings
        self.working_store = working_store or SQLiteWorkingStore(settings)

        # Mem0 OSS is the long-term memory backend.
        # If mem0ai isn't installed, raise an actionable error.
        self.mem0 = Mem0Backend(settings)
        self.memory = MemoryManager(working_store=self.working_store, mem0=self.mem0, settings=settings)

        self._openai_client = None
        if responder == "openai":
            self._openai_client = OpenAIClient(settings)
            self.responder: ResponderProto = OpenAIResponder(settings=settings, client=self._openai_client)
        else:
            self.responder = NaiveResponder()

        self._executor = ThreadPoolExecutor(max_workers=1)
        self._turn_counter: Dict[str, int] = {}
        self._inflight: Dict[str, Future] = {}

    def chat(self, user_id: str, user_message: str) -> str:
        # 1) retrieve
        retrieved = self.memory.retrieve(user_id, user_message)
        memory_block = MEMORY_CONTEXT_HEADER + "\n" + retrieved.to_prompt_block(include_working=False)

        # Verbose logging: print injected memory context
        if self.settings.verbose:
            print("\n" + "#"*80)
            print("[VERBOSE] Injected Memory Context:")
            print("#"*80)
            print(memory_block)
            print("#"*80 + "\n")

        # 2) history
        wm = self.working_store.get_working(user_id)
        history = [{"role": m.role, "content": m.content} for m in wm.messages]

        # 3) generate
        turn = self.responder.respond(
            instructions=AGENT_INSTRUCTIONS,
            memory_context=memory_block,
            history=history,
            user_message=user_message,
        )

        # 4) update working memory
        self.memory.add_working_message(user_id, "user", user_message)
        self.memory.add_working_message(user_id, "assistant", turn.assistant_reply)
        if turn.reasoning_summary:
            self.memory.add_reasoning_summary(user_id, turn.reasoning_summary)

        # 5) maybe consolidate
        self._turn_counter[user_id] = self._turn_counter.get(user_id, 0) + 1
        if self._turn_counter[user_id] >= self.settings.consolidate_every_n_user_turns:
            self._maybe_start_consolidation(user_id)
            self._turn_counter[user_id] = 0

        return turn.assistant_reply

    def _maybe_start_consolidation(self, user_id: str) -> None:
        # Mem0 uses an LLM to extract and reconcile facts.
        # For the default Mem0 OSS configuration, OpenAI credentials are required.
        if not self.settings.openai_api_key:
            return
        f = self._inflight.get(user_id)
        if f is not None and not f.done():
            return

        wm = self.working_store.get_working(user_id)
        need_msgs = self.settings.consolidate_every_n_user_turns * 2
        recent = wm.messages[-need_msgs:]

        # If working memory is configured smaller than consolidation window, skip.
        if len(recent) < need_msgs:
            return

        # turn_offset can be used to map source turns; keep it simple here.
        def _run_mem0_add() -> None:
            messages = [{"role": m.role, "content": m.content} for m in recent]

            # --- Step 1: Call LLM ourselves to extract & classify facts ---
            conversation_text = "\n".join(
                f"{'用户' if m['role'] == 'user' else '助手'}: {m['content']}" for m in messages
            )
            extraction_messages = [
                {"role": "system", "content": CUSTOM_FACT_EXTRACTION_PROMPT},
                {"role": "user", "content": conversation_text},
            ]

            try:
                if self._openai_client is not None:
                    raw_output = self._openai_client.generate_text(
                        model=self.settings.mem0_llm_model,
                        instructions=None,
                        messages=extraction_messages,
                    )
                else:
                    # Fallback: use Mem0's default add (no typing)
                    self.mem0.add(messages=messages, user_id=user_id)
                    return

                # --- Step 2: Parse JSON output ---
                # Strip markdown code fences if present
                cleaned = raw_output.strip()
                if cleaned.startswith("```"):
                    cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
                    if cleaned.endswith("```"):
                        cleaned = cleaned[:-3]
                    cleaned = cleaned.strip()

                extracted = json.loads(cleaned)
                raw_core = extracted.get("core_facts", [])
                raw_semantic = extracted.get("semantic_facts", [])

                # --- Fix misclassification: move SEMANTIC_STORY out of core_facts ---
                core_facts = []
                semantic_facts = list(raw_semantic)
                for fact in raw_core:
                    if fact.startswith("SEMANTIC_STORY:"):
                        semantic_facts.append(fact)
                    else:
                        core_facts.append(fact)
                # Also move any CORE_* accidentally put in semantic_facts
                corrected_semantic = []
                for fact in semantic_facts:
                    if fact.startswith("SEMANTIC_STORY:"):
                        corrected_semantic.append(fact)
                    else:
                        core_facts.append(fact)
                semantic_facts = corrected_semantic

                if self.settings.verbose:
                    print("\n" + "~" * 60)
                    print("[CONSOLIDATION] LLM extraction result:")
                    print(f"  Core facts ({len(core_facts)}):")
                    for f in core_facts:
                        print(f"    - {f}")
                    print(f"  Semantic facts ({len(semantic_facts)}):")
                    for f in semantic_facts:
                        print(f"    - {f}")
                    print("~" * 60 + "\n")

                # --- Step 3 & 4: Dedup + Store facts with infer=False ---
                # We implement our own dedup: for each new fact, search existing
                # memories with the same prefix type. If a match is found, UPDATE
                # the old entry; otherwise ADD a new one.
                ts = datetime.utcnow().isoformat()
                all_facts = [(f, "core") for f in core_facts] + [(f, "semantic") for f in semantic_facts]

                for fact, memory_type in all_facts:
                    prefix = fact.split(":")[0] + ":"  # e.g. "CORE_PRACTICE_PREF:"
                    metadata = {
                        "memory_type": memory_type,
                        "source": "consolidation",
                        "schema": "mindfulness_v1",
                        "timestamp": ts,
                    }

                    # Search existing memories for same-prefix entries
                    existing = self.mem0.search(
                        query=fact,
                        user_id=user_id,
                        limit=5,
                    )
                    # Find the best match with the same prefix
                    matched_hit = None
                    for hit in existing:
                        if hit.memory.startswith(prefix):
                            matched_hit = hit
                            break

                    if matched_hit is not None:
                        # UPDATE: replace old memory with new fact
                        if matched_hit.memory.strip() != fact.strip():
                            if self.settings.verbose:
                                print(f"  [DEDUP] UPDATE {matched_hit.id}: '{matched_hit.memory[:50]}' → '{fact[:50]}'")
                            self.mem0.update(
                                memory_id=matched_hit.id,
                                text=fact,
                                metadata=metadata,
                            )
                        else:
                            if self.settings.verbose:
                                print(f"  [DEDUP] SKIP (identical): '{fact[:60]}'")
                    else:
                        # ADD: no existing memory with this prefix
                        if self.settings.verbose:
                            print(f"  [DEDUP] ADD: '{fact[:60]}'")
                        self.mem0.add(
                            messages=fact,
                            user_id=user_id,
                            metadata=metadata,
                            infer=False,
                        )

            except Exception as e:
                if self.settings.verbose:
                    print(f"[CONSOLIDATION ERROR] {e}")
                # Fallback: use Mem0's default extraction
                fallback_metadata = {
                    "memory_type": "mixed",
                    "source": "consolidation_fallback",
                    "timestamp": datetime.utcnow().isoformat(),
                }
                self.mem0.add(
                    messages=messages,
                    user_id=user_id,
                    metadata=fallback_metadata,
                    enable_graph=self.settings.mem0_enable_graph,
                )

        self._inflight[user_id] = self._executor.submit(_run_mem0_add)

    def debug_dump(self, user_id: str) -> dict:
        """Return a JSON-serializable snapshot of all memory (for testing)."""

        # Retrieve with verbose disabled to avoid confusing logs during dump
        retrieved = self.memory.retrieve(user_id, query="memory dump", verbose_override=False)
        wm = self.working_store.get_working(user_id).model_dump(mode="json")
        
        # Convert Mem0Hit objects to JSON-serializable dicts, grouped by memory_type
        core_mems = []
        semantic_mems = []
        other_mems = []
        for h in self.mem0.get_all(user_id=user_id, limit=200):
            mem_dict = {
                "id": h.id,
                "memory": h.memory,
                "score": h.score,
                "created_at": h.created_at.isoformat() if h.created_at else None,
                "memory_type": (h.metadata or {}).get("memory_type", "unknown"),
                "metadata": h.metadata or {},
            }
            mt = mem_dict["memory_type"]
            if mt == "core":
                core_mems.append(mem_dict)
            elif mt == "semantic":
                semantic_mems.append(mem_dict)
            else:
                other_mems.append(mem_dict)
        
        return {
            "core_memory_view": retrieved.core.model_dump(mode="json"),
            "semantic_memory_view": [f.model_dump(mode="json") for f in retrieved.semantic],
            "working_memory": wm,
            "mem0_core": core_mems,
            "mem0_semantic": semantic_mems,
            "mem0_other": other_mems,
        }
