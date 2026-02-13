from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from memory.schemas import CoreMemory, MindfulnessProfile, Preferences, StressPattern, EpisodicEvent, SemanticFact, GraphTriple
from memory.mem0_backend import Mem0Hit


_KV_RE = re.compile(r"(\w+)\s*=\s*([^;]+)")


def _split_csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _parse_stress_pattern(text: str) -> tuple[str, Optional[str], list[str], list[str]]:
    # "pattern=<...>; frequency=<...>; triggers=...; obstacles=..."
    payload = text.split(":", 1)[1].strip() if ":" in text else text
    parts = [p.strip() for p in payload.split(";") if p.strip()]
    kv = {}
    for p in parts:
        m = _KV_RE.search(p)
        if m:
            kv[m.group(1)] = m.group(2).strip()
    pattern = kv.get("pattern", payload)
    frequency = kv.get("frequency")
    triggers = _split_csv(kv.get("triggers", ""))
    obstacles = _split_csv(kv.get("obstacles", ""))
    return pattern, frequency, triggers, obstacles


def _parse_score(text: str) -> dict[str, float]:
    # "awareness=.., attention=.., ..."
    payload = text.split(":", 1)[1].strip() if ":" in text else text
    kv: dict[str, float] = {}
    for part in payload.split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k = k.strip()
        try:
            kv[k] = float(v.strip())
        except Exception:
            continue
    return kv


@dataclass
class ParsedMemories:
    core: CoreMemory
    episodic: list[EpisodicEvent]
    semantic: list[SemanticFact]
    triples: list[GraphTriple]


def parse_hits_to_views(user_id: str, hits: list[Mem0Hit]) -> ParsedMemories:
    """Convert Mem0 memories (typed strings) into the demo's 4 buckets."""

    core = CoreMemory(user_id=user_id)
    mp: MindfulnessProfile = core.mindfulness_profile
    pref: Preferences = core.preferences

    episodic: list[EpisodicEvent] = []
    semantic: list[SemanticFact] = []
    triples: list[GraphTriple] = []

    # Keep track of the most recent score memory id/text
    latest_score_ts: Optional[datetime] = None
    latest_score: Optional[dict[str, float]] = None

    # Use order as a weak proxy for recency if timestamps are missing.
    for h in hits:
        text = (h.memory or "").strip()
        if not text:
            continue

        ts = h.created_at

        if text.startswith("CORE_TRAIT:"):
            trait = text.split(":", 1)[1].strip()
            if trait and trait not in core.personality_traits:
                core.personality_traits.append(trait)
            continue

        if text.startswith("CORE_PRACTICE_PREF:"):
            p = text.split(":", 1)[1].strip()
            if p and p not in pref.practice_preferences:
                pref.practice_preferences.append(p)
            continue

        if text.startswith("CORE_CONVERSATION_PREF:"):
            p = text.split(":", 1)[1].strip()
            if p and p not in pref.conversation_preferences:
                pref.conversation_preferences.append(p)
            continue

        if text.startswith("MINDFULNESS_STRESS_PATTERN:"):
            pattern, frequency, triggers, obstacles = _parse_stress_pattern(text)
            sp = StressPattern(pattern=pattern, frequency=frequency, triggers=triggers, obstacles=obstacles)
            # de-dup by (pattern, frequency)
            exists = any((x.pattern == sp.pattern and x.frequency == sp.frequency) for x in mp.stress_patterns)
            if not exists:
                mp.stress_patterns.append(sp)
            continue

        if text.startswith("MINDFULNESS_STRESS_SOURCE:"):
            src = text.split(":", 1)[1].strip()
            if src and src not in mp.stress_sources:
                mp.stress_sources.append(src)
            continue

        if text.startswith("MINDFULNESS_PRACTICE_OBSTACLE:"):
            ob = text.split(":", 1)[1].strip()
            if ob and ob not in mp.practice_obstacles:
                mp.practice_obstacles.append(ob)
            continue

        if text.startswith("MINDFULNESS_SCORE:"):
            s = _parse_score(text)
            if s:
                # pick the latest timestamp if available; otherwise last seen wins
                if latest_score_ts is None or (ts is not None and ts >= latest_score_ts):
                    latest_score_ts = ts or latest_score_ts
                    latest_score = s
            continue

        if text.startswith("EPISODIC_PRACTICE:"):
            summary = text.split(":", 1)[1].strip()
            episodic.append(
                EpisodicEvent(
                    id=h.id,
                    user_id=user_id,
                    ts=ts or datetime.utcnow(),
                    event_type="practice",
                    summary=summary,
                    payload={},
                )
            )
            continue

        if text.startswith("SEMANTIC_STORY:"):
            fact = text.split(":", 1)[1].strip()
            semantic.append(
                SemanticFact(
                    id=h.id,
                    user_id=user_id,
                    created_at=ts or datetime.utcnow(),
                    fact_text=fact,
                    tags=["story"],
                    confidence=0.7,
                    source_turns=[],
                )
            )
            continue

        if text.startswith("TRIPLE:"):
            payload = text.split(":", 1)[1].strip()
            kv = {}
            for p in payload.split(";"):
                p = p.strip()
                m = _KV_RE.search(p)
                if m:
                    kv[m.group(1)] = m.group(2).strip()
            subj = kv.get("subj") or ""
            rel = kv.get("rel") or ""
            obj = kv.get("obj") or ""
            if subj and rel and obj:
                triples.append(
                    GraphTriple(
                        id=h.id,
                        user_id=user_id,
                        created_at=ts or datetime.utcnow(),
                        subj=subj,
                        rel=rel,
                        obj=obj,
                        source="mem0",
                    )
                )
            continue

        # Default bucket: treat as semantic fact (untyped memory)
        semantic.append(
            SemanticFact(
                id=h.id,
                user_id=user_id,
                created_at=ts or datetime.utcnow(),
                fact_text=text,
                tags=[],
                confidence=0.5,
                source_turns=[],
            )
        )

    # Apply latest scores
    if latest_score:
        mp.awareness = float(latest_score.get("awareness", mp.awareness))
        mp.attention = float(latest_score.get("attention", mp.attention))
        mp.non_judging = float(latest_score.get("non_judging", mp.non_judging))
        mp.acceptance = float(latest_score.get("acceptance", mp.acceptance))
        mp.compassion = float(latest_score.get("compassion", mp.compassion))
        mp.updated_at = latest_score_ts or datetime.utcnow()

    core.updated_at = datetime.utcnow()

    # Sort episodic newest-first
    episodic.sort(key=lambda e: e.ts, reverse=True)
    semantic.sort(key=lambda f: f.created_at, reverse=True)
    triples.sort(key=lambda t: t.created_at, reverse=True)

    return ParsedMemories(core=core, episodic=episodic, semantic=semantic, triples=triples)
