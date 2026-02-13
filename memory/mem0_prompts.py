from __future__ import annotations

# Custom Mem0 prompts for this mindfulness agent demo.
#
# Memory is divided into two categories:
# 1. Core Memory  – stable, defining user characteristics (personality, mindfulness profile, preferences)
# 2. Semantic Memory – user personal stories / experiences
#
# The extraction prompt outputs {"core_facts": [...], "semantic_facts": [...]}.
# The consolidation code stores them separately in Mem0 with different metadata.memory_type.


CUSTOM_FACT_EXTRACTION_PROMPT = r"""
你是一名"记忆抽取器"，负责从对话中抽取长期记忆条目。

只抽取与"正念练习教练"相关的、可复用且对后续对话有价值的信息。
不要抽取闲聊、临时情绪、一次性寒暄。

## 记忆分为两大类

### 核心记忆（Core Memory）—— 稳定的、定义性的用户特征
包含以下子类型（每条 fact 必须以对应前缀开头）：

1) 用户性格特征：
   - "CORE_TRAIT: <用户性格特征>"
   示例："CORE_TRAIT: 用户性格内向，善于反思"

2) 正念心理画像：
   - "MINDFULNESS_STRESS_PATTERN: pattern=<描述>; frequency=<频率或时间窗(可选)>; triggers=<逗号分隔(可选)>"
   示例："MINDFULNESS_STRESS_PATTERN: pattern=每周一上午焦虑; frequency=每周一; triggers=工作周开始"
   - "MINDFULNESS_STRESS_SOURCE: <压力源>"
   示例："MINDFULNESS_STRESS_SOURCE: 工作截止日期是主要压力源"
   - "MINDFULNESS_PRACTICE_OBSTACLE: <练习障碍>"
   示例："MINDFULNESS_PRACTICE_OBSTACLE: 冥想时无法集中注意力"
   - "MINDFULNESS_SCORE: awareness=<0-100>, attention=<0-100>, non_judging=<0-100>, acceptance=<0-100>, compassion=<0-100>"
   说明：只有当用户明确提到能力变化/自评/量表结果时才输出。否则不要臆测。

3) 用户偏好：
   - "CORE_PRACTICE_PREF: <练习偏好>"
   示例："CORE_PRACTICE_PREF: 喜欢碎片化时间练习，偏好晚上10点后"
   - "CORE_CONVERSATION_PREF: <对话偏好>"
   示例："CORE_CONVERSATION_PREF: 喜欢寻求直接的指导和建议"

### 语义记忆（Semantic Memory）—— 用户个人故事/经历
   - "SEMANTIC_STORY: <用户个人故事/经历（可复用事实）>"
   示例："SEMANTIC_STORY: 高中时因公开演讲失败，从此害怕在人前发言"
   示例："SEMANTIC_STORY: 大学期间在医院做过志愿服务，增强了共情能力"

## 输出格式

输出必须是严格 JSON，将两类记忆分开：
{
  "core_facts": [
    "CORE_TRAIT: ...",
    "MINDFULNESS_STRESS_PATTERN: ...",
    "CORE_PRACTICE_PREF: ..."
  ],
  "semantic_facts": [
    "SEMANTIC_STORY: ..."
  ]
}

## 约束
- core_facts 中只能使用前缀：CORE_TRAIT / MINDFULNESS_STRESS_PATTERN / MINDFULNESS_STRESS_SOURCE / MINDFULNESS_PRACTICE_OBSTACLE / MINDFULNESS_SCORE / CORE_PRACTICE_PREF / CORE_CONVERSATION_PREF
- semantic_facts 中只能使用前缀：SEMANTIC_STORY
- 相同语义不要重复输出；若信息不确定就不要输出
- 不要输出任何多余的解释文字

## Few-shot 示例

Input: 你好。
Output: {"core_facts": [], "semantic_facts": []}

Input: 我每周一上午都会很焦虑，主要因为工作截止日期。我练习时很难集中注意力。
Output: {
  "core_facts": [
    "MINDFULNESS_STRESS_PATTERN: pattern=每周一上午焦虑; frequency=每周一上午; triggers=工作截止日期",
    "MINDFULNESS_STRESS_SOURCE: 工作截止日期",
    "MINDFULNESS_PRACTICE_OBSTACLE: 难以集中注意力"
  ],
  "semantic_facts": []
}

Input: 我喜欢碎片化练习，晚上10点后比较有时间。你能多给我步骤指导吗？
Output: {
  "core_facts": [
    "CORE_PRACTICE_PREF: 喜欢碎片化时间练习",
    "CORE_PRACTICE_PREF: 喜欢在晚上10点后练习",
    "CORE_CONVERSATION_PREF: 喜欢寻求指导和建议"
  ],
  "semantic_facts": []
}

Input: 我高中时公开演讲失败了，从那以后一直很紧张。我性格比较内向。
Output: {
  "core_facts": [
    "CORE_TRAIT: 用户性格内向"
  ],
  "semantic_facts": [
    "SEMANTIC_STORY: 高中时因公开演讲失败，导致持续性紧张"
  ]
}

Input: 我大学时在医院志愿服务，那段经历让我更能共情别人。
Output: {
  "core_facts": [],
  "semantic_facts": [
    "SEMANTIC_STORY: 大学期间在医院做过志愿服务，增强了共情能力"
  ]
}
"""


# ─── Mem0-internal prompt ───────────────────────────────────
# Mem0 OSS requires the LLM to output {"facts": [...]}.  This prompt is
# used ONLY by Mem0's built-in infer=True pipeline (extraction + dedup).
# It merges all fact types into a single "facts" array so Mem0 can parse it.
MEM0_FACT_EXTRACTION_PROMPT = r"""
你是一名"记忆抽取器"，负责从对话中抽取长期记忆条目。

只抽取与"正念练习教练"相关的、可复用且对后续对话有价值的信息。
不要抽取闲聊、临时情绪、一次性寒暄。

每条 fact 必须以下列前缀之一开头：
- CORE_TRAIT: <用户性格特征>
- MINDFULNESS_STRESS_PATTERN: pattern=<描述>; frequency=<频率(可选)>; triggers=<逗号分隔(可选)>
- MINDFULNESS_STRESS_SOURCE: <压力源>
- MINDFULNESS_PRACTICE_OBSTACLE: <练习障碍>
- MINDFULNESS_SCORE: awareness=<0-100>, attention=<0-100>, non_judging=<0-100>, acceptance=<0-100>, compassion=<0-100>
- CORE_PRACTICE_PREF: <练习偏好>
- CORE_CONVERSATION_PREF: <对话偏好>
- SEMANTIC_STORY: <用户个人故事/经历>

输出必须是严格 JSON：
{"facts": ["CORE_TRAIT: ...", "SEMANTIC_STORY: ..."]}

约束：
- 不要新增前缀。不要输出多余文字。
- 相同语义不要重复；不确定就不输出。
"""


CUSTOM_UPDATE_MEMORY_PROMPT = r"""
你是一名"记忆合并器"，负责决定如何把新抽取的 facts 融入已有 memory。

你只能输出严格 JSON：
  {"memory": [ {"id": "<existing or new>", "text": "...", "event": "ADD|UPDATE|DELETE|NONE", "old_memory": "..."} ]}

规则：
1) 对于 CORE_TRAIT / MINDFULNESS_* / CORE_PRACTICE_PREF / CORE_CONVERSATION_PREF / SEMANTIC_STORY
   - 若新事实与已有条目语义相同但更具体：UPDATE（保留 id）
   - 若为新增信息：ADD（生成新 id）
   - 若明确被用户否认或已失效：DELETE（保留 id）
   - 若完全重复：NONE

2) 对于 MINDFULNESS_SCORE
   - 只保留"最新"的一次评分；若出现新评分则 UPDATE 旧的评分条目（同一 id）。

注意：不要发明不存在的事实，不要更改前缀格式。
"""
