# Verbose Log 功能说明

## 功能概述

新增的 verbose log 功能可以在每轮对话时打印：
1. **检索到的记忆**：memory_id + 摘要 + 相似度分数 + categories + metadata
2. **注入的 Memory Context**：最终传给 LLM 的完整记忆上下文

## 启用方式

### 方式 1：环境变量
```bash
export VERBOSE=1
python -m scripts.cli_chat
```

### 方式 2：修改 run.sh
```bash
export VERBOSE=1
export OPENAI_API_KEY="111"
export OPENAI_BASE_URL="http://4.155.72.80:10189"
python -m scripts.cli_chat
```

### 方式 3：在代码中修改
```python
from mem_agent.config import Settings

settings = Settings(verbose=True)
agent = MindfulnessAgent(settings=settings)
```

## 输出示例

### 1. 检索到的记忆列表

```
================================================================================
[VERBOSE] Retrieved 5 memories for query: '我最近睡不着...'
================================================================================

[1] ID: mem_a1b2c3d4e5f6
    Score: 0.8523
    Memory: MINDFULNESS_STRESS_SOURCE: 睡眠困扰
    Categories: stress_management, sleep_issue
    Metadata: {'source': 'consolidation', 'schema': 'mindfulness_v1', 'timestamp': '2026-02-10T10:00:00'}

[2] ID: mem_b2c3d4e5f6g7
    Score: 0.7891
    Memory: CORE_PRACTICE_PREF: 喜欢碎片化时间练习
    Categories: user_preference, practice_style
    Metadata: {'source': 'consolidation', 'schema': 'mindfulness_v1'}

[3] ID: mem_c3d4e5f6g7h8
    Score: 0.7654
    Memory: MINDFULNESS_STRESS_PATTERN: pattern=周期性失眠; frequency=每周3-4次; triggers=工作压力; obstacl...
    Categories: stress_management
    Metadata: {'source': 'consolidation', 'turn_count': 5}

[4] ID: mem_d4e5f6g7h8i9
    Score: 0.7234
    Memory: CORE_TRAIT: 性格内向，喜欢独处
    Categories: user_preference
    Metadata: {}

[5] ID: mem_e5f6g7h8i9j0
    Score: 0.6890
    Memory: EPISODIC_PRACTICE: 进行了2分钟呼吸练习；反馈：更放松；难点：走神
    Categories: practice_feedback
    Metadata: {}

================================================================================
```

### 2. 注入的 Memory Context

```
################################################################################
[VERBOSE] Injected Memory Context:
################################################################################
[Memory Context]
下面是从记忆模块检索到的用户长期记忆摘要，用于个性化回答：

【核心记忆 Core Memory】
性格特征：
- 性格内向，喜欢独处

练习偏好：
- 喜欢碎片化时间练习
- 喜欢在晚上10点后练习

对话偏好：
- 喜欢寻求指导和建议

【正念心理画像】
压力模式：
- 周期性失眠（每周3-4次）；触发因素：工作压力

压力源：
- 睡眠困扰
- 工作压力

练习障碍：
- 难以集中注意力

五维得分：
- 觉察力: 50
- 注意力: 50
- 不评判: 50
- 接纳度: 50
- 慈悲心: 50

【情境记忆 Episodic】
- 进行了2分钟呼吸练习；反馈：更放松；难点：走神

【语义事实 Semantic】
无

【知识三元组 Graph】
无
################################################################################
```

## 日志格式说明

### 检索记忆日志
- **分隔线**：`====` 包围
- **标题**：显示检索到的记忆数量和查询关键词
- **每条记忆**：
  - `ID`: Mem0 生成的唯一标识符（格式：`mem_xxx`）
  - `Score`: 向量相似度分数（0-1，越高越相关）
  - `Memory`: 记忆内容（超过100字符会截断）
  - `Categories`: LLM 生成的分类标签（可选）
  - `Metadata`: 元数据（来源、时间戳等）

### Memory Context 日志
- **分隔线**：`####` 包围
- **内容**：完整的结构化记忆上下文，按 Core/Mindfulness/Episodic/Semantic/Graph 分类

## 使用场景

1. **调试记忆检索**：查看查询是否返回了相关记忆
2. **优化相似度阈值**：观察 score 分布，决定是否需要调整 top_k
3. **验证记忆分类**：检查 categories 和前缀标签是否正确
4. **理解 Agent 行为**：了解 Agent 基于哪些记忆做出回复
5. **排查问题**：当 Agent 回答不符合预期时，查看是否是记忆检索的问题

## 性能影响

- ⚠️ 启用 verbose 模式会输出大量日志，**不建议在生产环境使用**
- ✅ 日志输出使用 `print()`，不阻塞主流程
- ✅ 对对话性能影响可忽略（仅增加终端 I/O）

## 禁用方式

```bash
# 不设置 VERBOSE 环境变量，或设置为 0
export VERBOSE=0
python -m scripts.cli_chat
```

或者在运行时不导出该环境变量。
