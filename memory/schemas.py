from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class StressPattern(BaseModel):
    pattern: str = Field(..., description="周期性的压力模式描述")
    frequency: Optional[str] = Field(None, description="例如: 每周一上午")
    triggers: list[str] = Field(default_factory=list, description="压力触发因素")
    obstacles: list[str] = Field(default_factory=list, description="练习障碍")
    last_seen: Optional[datetime] = None


class MindfulnessProfile(BaseModel):
    """A lightweight mindfulness psychological profile."""

    stress_patterns: list[StressPattern] = Field(default_factory=list)
    stress_sources: list[str] = Field(default_factory=list)
    practice_obstacles: list[str] = Field(default_factory=list)

    # Five-dimension score, 0~100
    awareness: float = 50
    attention: float = 50
    non_judging: float = 50
    acceptance: float = 50
    compassion: float = 50

    updated_at: datetime = Field(default_factory=datetime.utcnow)


class Preferences(BaseModel):
    practice_preferences: list[str] = Field(default_factory=list)
    conversation_preferences: list[str] = Field(default_factory=list)


class CoreMemory(BaseModel):
    user_id: str
    personality_traits: list[str] = Field(default_factory=list)
    mindfulness_profile: MindfulnessProfile = Field(default_factory=MindfulnessProfile)
    preferences: Preferences = Field(default_factory=Preferences)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str
    ts: datetime = Field(default_factory=datetime.utcnow)


class ReasoningSummary(BaseModel):
    ts: datetime = Field(default_factory=datetime.utcnow)
    summary: str


class WorkingMemory(BaseModel):
    user_id: str
    messages: list[ChatMessage] = Field(default_factory=list)
    reasoning_summaries: list[ReasoningSummary] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class EpisodicEvent(BaseModel):
    id: Optional[str] = None
    user_id: str
    ts: datetime = Field(default_factory=datetime.utcnow)
    event_type: str
    summary: str
    payload: dict[str, Any] = Field(default_factory=dict)


class SemanticFact(BaseModel):
    id: Optional[str] = None
    user_id: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    fact_text: str
    tags: list[str] = Field(default_factory=list)
    confidence: float = 0.7
    source_turns: list[int] = Field(default_factory=list)


class GraphTriple(BaseModel):
    id: Optional[str] = None
    user_id: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    subj: str
    rel: str
    obj: str
    source: str | None = None


class RetrievedMemory(BaseModel):
    core: CoreMemory
    working_messages: list[ChatMessage]
    episodic: list[EpisodicEvent]
    semantic: list[SemanticFact]
    triples: list[GraphTriple]

    def to_prompt_block(self, include_working: bool = False) -> str:
        """Human-readable memory block injected into the system prompt.

        By default we do NOT include working memory, because the agent will
        usually pass recent raw messages as normal conversation context.
        """

        cm = self.core
        mp = cm.mindfulness_profile
        pref = cm.preferences

        lines: list[str] = []
        lines.append("[Core Memory]")
        if cm.personality_traits:
            lines.append("- 用户性格特征: " + "；".join(cm.personality_traits))
        else:
            lines.append("- 用户性格特征: (暂无)")

        lines.append("- 正念心理画像:")
        if mp.stress_patterns:
            for sp in mp.stress_patterns[:6]:
                chunk = f"  * {sp.pattern}"
                if sp.frequency:
                    chunk += f"（{sp.frequency}）"
                if sp.triggers:
                    chunk += "；触发:" + ",".join(sp.triggers)
                if sp.obstacles:
                    chunk += "；障碍:" + ",".join(sp.obstacles)
                lines.append(chunk)
        else:
            lines.append("  * (暂无)")

        if mp.stress_sources:
            lines.append("  * 压力源: " + "；".join(mp.stress_sources))
        if mp.practice_obstacles:
            lines.append("  * 练习障碍: " + "；".join(mp.practice_obstacles))

        lines.append(
            "  * 五维得分(0-100): "
            f"觉察{mp.awareness:.0f} / 专注{mp.attention:.0f} / 不评判{mp.non_judging:.0f} / "
            f"接纳{mp.acceptance:.0f} / 慈悲{mp.compassion:.0f}"
        )

        lines.append("- 用户偏好:")
        lines.append("  * 练习偏好: " + ("；".join(pref.practice_preferences) if pref.practice_preferences else "(暂无)"))
        lines.append(
            "  * 对话偏好: " + ("；".join(pref.conversation_preferences) if pref.conversation_preferences else "(暂无)")
        )

        if include_working:
            lines.append("\n[Working Memory - Recent raw turns]")
            for m in self.working_messages:
                role = "U" if m.role == "user" else ("A" if m.role == "assistant" else "S")
                content = m.content.replace("\n", " ")
                lines.append(f"- {role}: {content}")

        if self.episodic:
            lines.append("\n[Episodic Memory - Highlights]")
            for e in self.episodic[:6]:
                lines.append(f"- ({e.ts.date()}) {e.event_type}: {e.summary}")

        if self.semantic:
            lines.append("\n[Semantic Memory - Facts]")
            for f in self.semantic[:8]:
                tag = ("[" + ",".join(f.tags) + "] ") if f.tags else ""
                lines.append(f"- {tag}{f.fact_text}")

        if self.triples:
            lines.append("\n[Graph Memory - Triples]")
            for t in self.triples[:10]:
                lines.append(f"- ({t.subj}) -{t.rel}-> ({t.obj})")

        return "\n".join(lines)
