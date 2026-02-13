# 记忆分类系统 (Memory Classification System)

本文档说明如何使用 metadata 区分核心记忆（Core Memory）与语义记忆（Semantic Memory）。

## 记忆类型定义

### 1. 核心记忆（Core Memory）
**稳定的、定义性的用户特征**

#### 1.1 用户性格特征
- **前缀**: `CORE_TRAIT:`
- **示例**: `CORE_TRAIT: 用户性格内向，善于反思`
- **用途**: 描述用户的基本性格特质

#### 1.2 正念心理画像
用户在正念练习相关的心理特征：

##### 压力模式
- **前缀**: `MINDFULNESS_STRESS_PATTERN:`
- **格式**: `pattern=<描述>; frequency=<频率>; triggers=<触发因素>`
- **示例**: `MINDFULNESS_STRESS_PATTERN: pattern=每周一上午焦虑; frequency=每周; triggers=工作周开始`

##### 压力源
- **前缀**: `MINDFULNESS_STRESS_SOURCE:`
- **示例**: `MINDFULNESS_STRESS_SOURCE: 工作截止日期是主要压力源`

##### 练习障碍
- **前缀**: `MINDFULNESS_PRACTICE_OBSTACLE:`
- **示例**: `MINDFULNESS_PRACTICE_OBSTACLE: 冥想时无法集中注意力`

##### 能力评分
- **前缀**: `MINDFULNESS_SCORE:`
- **格式**: `awareness=<0-100>, attention=<0-100>, non_judging=<0-100>, acceptance=<0-100>, compassion=<0-100>`
- **注意**: 仅当用户明确提到自评或量表结果时才记录

#### 1.3 用户偏好

##### 练习偏好
- **前缀**: `CORE_PRACTICE_PREF:`
- **示例**: 
  - `CORE_PRACTICE_PREF: 喜欢碎片化时间练习`
  - `CORE_PRACTICE_PREF: 喜欢在晚上10点后练习`

##### 对话偏好
- **前缀**: `CORE_CONVERSATION_PREF:`
- **示例**: `CORE_CONVERSATION_PREF: 喜欢寻求指导和建议`

---

### 2. 语义记忆（Semantic Memory）
**用户个人故事和经历**

- **前缀**: `SEMANTIC_STORY:`
- **示例**: 
  - `SEMANTIC_STORY: 高中时因公开演讲失败，导致紧张反刍`
  - `SEMANTIC_STORY: 大学期间在医院做过志愿服务，增强了共情能力`
- **用途**: 记录用户分享的个人经历，有助于理解其当前心理状态的形成背景

---

### 3. 情境记忆（Episodic Memory）
**具体的练习事件记录（可选）**

- **前缀**: `EPISODIC_PRACTICE:`
- **示例**: `EPISODIC_PRACTICE: 进行了2分钟呼吸练习；反馈：更放松；难点：走神`
- **用途**: 记录用户报告的具体练习过程和体验

---

## Metadata 结构

在存储到 Mem0 时，**每条 fact 单独存储**，并附带以下 metadata：

```python
{
    "memory_type": "core",       # 或 "semantic"
    "source": "consolidation",
    "schema": "mindfulness_v1",
    "timestamp": "2026-02-10T12:34:56.789012"
}
```

> 注意：每条记忆的 `memory_type` 字段用于区分核心记忆（`"core"`）和语义记忆（`"semantic"`），
> 并在按类型检索时作为 metadata filter 使用。

## 如何区分记忆类型

### 方法1: 通过前缀识别（推荐）

每个存储的 fact 都以固定前缀开头，可以通过前缀判断类型：

```python
def get_memory_type(fact: str) -> str:
    """根据 fact 前缀判断记忆类型"""
    core_prefixes = [
        "CORE_TRAIT:", "CORE_PRACTICE_PREF:", "CORE_CONVERSATION_PREF:",
        "MINDFULNESS_STRESS_PATTERN:", "MINDFULNESS_STRESS_SOURCE:",
        "MINDFULNESS_PRACTICE_OBSTACLE:", "MINDFULNESS_SCORE:"
    ]
    
    if fact.startswith("SEMANTIC_STORY:"):
        return "semantic"
    elif fact.startswith("EPISODIC_PRACTICE:"):
        return "episodic"
    elif any(fact.startswith(p) for p in core_prefixes):
        return "core"
    else:
        return "unknown"
```

### 方法2: 使用 retrieve_by_type 方法

`MemoryManager` 提供了按类型检索的便捷方法：

```python
# 只检索核心记忆
core_memories = memory_manager.retrieve_by_type(
    user_id="test_user",
    query="用户的压力模式",
    memory_type="core",
    limit=5
)

# 只检索语义记忆（个人故事）
semantic_memories = memory_manager.retrieve_by_type(
    user_id="test_user",
    query="用户的个人经历",
    memory_type="semantic",
    limit=5
)
```

## 使用场景

### 场景1: 分析用户画像
检索所有核心记忆，了解用户的稳定特征：
```python
core_hits = memory_manager.retrieve_by_type(
    user_id=user_id,
    query="用户画像",
    memory_type="core",
    limit=20
)
```

### 场景2: 理解用户背景
检索语义记忆，了解用户的个人故事：
```python
story_hits = memory_manager.retrieve_by_type(
    user_id=user_id,
    query="用户经历",
    memory_type="semantic",
    limit=10
)
```

### 场景3: 查看练习历史
检索情境记忆，分析练习效果：
```python
practice_hits = memory_manager.retrieve_by_type(
    user_id=user_id,
    query="练习记录",
    memory_type="episodic",
    limit=15
)
```

## 提取规则

LLM 在提取记忆时会遵循以下规则：

1. **必须使用指定前缀**: 不能创建新前缀
2. **仅提取明确信息**: 不推断或臆测
3. **避免重复**: 相同语义的信息不重复输出
4. **保持简洁**: 每个 fact 应该是独立的、可复用的信息单元

## 查看记忆分类

使用 `:dump` 命令查看所有记忆时，每个 fact 的前缀会显示其类型：

```
Core Memory:
  - CORE_TRAIT: 用户性格内向
  - MINDFULNESS_STRESS_SOURCE: 工作截止日期
  - CORE_PRACTICE_PREF: 喜欢晚间练习

Semantic Memory:
  - SEMANTIC_STORY: 高中演讲失败经历

Working Memory: [最近对话]
```

## 技术实现

- **提取**: 使用自定义 `CUSTOM_FACT_EXTRACTION_PROMPT`
- **存储**: 通过 Mem0 OSS 存储，metadata 标记批次类型
- **检索**: 结合向量搜索和前缀过滤
- **解析**: `mem0_parser.py` 根据前缀将 facts 分类到不同视图

---

## 常见问题

**Q: 为什么不直接在 Mem0 的 categories 字段中存储类型？**  
A: Mem0 OSS 的 `categories` 字段当前不会从 LLM 提取输出中自动填充。使用前缀方案更可靠，且与现有代码兼容。

**Q: 可以同时属于多个类型吗？**  
A: 不行。每个 fact 只能有一个前缀，属于一个明确的类型。如果信息跨多个类型，应拆分成多个 facts。

**Q: 如何添加新的记忆类型？**  
A: 需要修改以下位置：
1. `memory/mem0_prompts.py` - 添加新前缀定义（`CUSTOM_FACT_EXTRACTION_PROMPT` 和 `MEM0_FACT_EXTRACTION_PROMPT`）
2. `agent/agent.py` - 更新巩固流程中的前缀校正逻辑
3. `memory/mem0_backend.py` - 更新 `search_by_memory_type` 中的 `prefix_map`
4. `memory/mem0_parser.py` - 添加新类型的解析逻辑
