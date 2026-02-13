# Mindfulness Agent + Mem0（官方）长期记忆 Demo

该 Demo 将你之前的“两模块架构”（回复模块 + 记忆模块）切换为：

1) 回复模块：OpenAI API 生成回复（可选 naive stub）。
2) 记忆模块：使用官方 **Mem0 OSS (mem0ai)** 作为长期记忆层；Working Memory 仍保留在本地 SQLite。

核心链路保持不变：
- 每轮对话：Mem0 检索 → 结果注入 system prompt（Memory Context）→ 回复
- 每累计 N 轮：后台线程调用 Mem0 `add(...)` 做一次巩固（让 Mem0 抽取/合并/删除记忆）

---

## 目录结构

- `agent/`
  - `agent.py`: 主 Agent（检索→注入→回复→写入 Working→异步巩固）
  - `prompts.py`: 角色系统指令（正念教练）
  - `responder.py`: OpenAI 回复器（可同时产出“回复 + 推理摘要”）
  - `naive_responder.py`: 简易回复器（便于专注测试记忆模块）

- `memory/`
  - `schemas.py`: 视图层 schema（Core/Working/Episodic/Semantic/Graph）
  - `working_store_sqlite.py`: Working Memory 本地存储（最近 5–10 轮原文 + 推理摘要）
  - `mem0_backend.py`: Mem0 OSS 封装（add/search/get_all/update/delete/delete_all）
  - `mem0_prompts.py`: 领域自定义抽取/更新 prompt（输出强类型 facts）
  - `mem0_parser.py`: 将 Mem0 memories（字符串 facts）解析回 Core/Episodic/Semantic/Triples 视图
  - `manager.py`: 记忆模块统一入口（Working + Mem0）

- `scripts/`
  - `cli_chat.py`: 命令行对话（推荐）
  - `simulate_mem0_local.py`: 固定脚本对话（用于验证 Mem0 抽取/检索是否命中）

- `mem_agent/`
  - `config.py`: 运行时配置（环境变量读取、模型/存储/巩固等参数）
  - `openai_client.py`: OpenAI SDK 封装（支持 Responses API 和结构化输出）

- `app/api.py`: FastAPI 服务（便于接入 APP）

---

## 记忆分块与你的字段对应

**🆕 记忆分类系统**: 详细文档请参考 [MEMORY_CLASSIFICATION.md](./MEMORY_CLASSIFICATION.md)

注意：Mem0 本质上存储的是"可检索的记忆文本 + 元数据"。为满足你要的 Core/Working/Episodic/Semantic/Graph 分块，本 Demo 采用了"强类型 fact 字符串"策略：

- 抽取时由 `memory/mem0_prompts.py` 约束输出格式：`{"facts": ["CORE_TRAIT: ...", "MINDFULNESS_STRESS_PATTERN: ...", ...]}`
- 检索时由 `memory/mem0_parser.py` 解析这些前缀，重建结构化视图。
- **通过 metadata 和前缀区分记忆类型**：核心记忆（Core Memory）使用 CORE_*/MINDFULNESS_* 前缀，语义记忆（Semantic Memory）使用 SEMANTIC_STORY 前缀。

### Core Memory（由 Mem0 存储，解析为结构化视图）

#### 1. 用户性格特征
- **前缀**: `CORE_TRAIT: ...`
- **示例**: `CORE_TRAIT: 用户性格内向，善于反思`

#### 2. 正念心理画像
- **压力模式**: `MINDFULNESS_STRESS_PATTERN: pattern=...; frequency=...; triggers=...`
  - 示例: `MINDFULNESS_STRESS_PATTERN: pattern=每周一上午焦虑; frequency=每周; triggers=工作周开始`
- **压力源**: `MINDFULNESS_STRESS_SOURCE: ...`
  - 示例: `MINDFULNESS_STRESS_SOURCE: 工作截止日期`
- **练习障碍**: `MINDFULNESS_PRACTICE_OBSTACLE: ...`
  - 示例: `MINDFULNESS_PRACTICE_OBSTACLE: 冥想时无法集中注意力`
- **五维得分**: `MINDFULNESS_SCORE: awareness=.., attention=.., non_judging=.., acceptance=.., compassion=..`
  - 仅当用户明确提到自评或量表结果时才记录

#### 3. 用户偏好
- **练习偏好**: `CORE_PRACTICE_PREF: ...`
  - 示例: `CORE_PRACTICE_PREF: 喜欢碎片化时间练习`, `CORE_PRACTICE_PREF: 喜欢在晚上10点后练习`
- **对话偏好**: `CORE_CONVERSATION_PREF: ...`
  - 示例: `CORE_CONVERSATION_PREF: 喜欢寻求指导和建议`

### Semantic Memory - 语义记忆（由 Mem0 存储，解析为事实视图）
- **用户个人故事/经历**: `SEMANTIC_STORY: ...`
  - 示例: `SEMANTIC_STORY: 高中时因公开演讲失败，导致紧张反刍`
  - 示例: `SEMANTIC_STORY: 大学期间在医院做过志愿服务，增强了共情能力`

### Working Memory（本地 SQLite）
- 最近 5–10 轮原始对话：`WorkingMemory.messages[]`
- 模型最近的“推理过程”：本 Demo 用“不含思维链”的 `reasoning_summary` 存入 `WorkingMemory.reasoning_summaries[]`

### Episodic Memory - 情境记忆（由 Mem0 存储，解析为事件视图）
- **练习记录/进度/反馈**: `EPISODIC_PRACTICE: ...`
  - 示例: `EPISODIC_PRACTICE: 进行了2分钟呼吸练习；反馈：更放松；难点：走神`

### Graph Memory（以文本三元组形式存入 Mem0）
- `TRIPLE: subj=...; rel=...; obj=...`

如果你后续希望使用 Mem0 的"Graph Memory"后端（Neo4j/Memgraph/Kuzu 等），可在 Mem0 的配置里启用（本 Demo 提供 `MEM0_ENABLE_GRAPH=1` 开关，但本地是否真正生效取决于你的 Mem0 配置）。

---

## 按记忆类型检索

新增 `retrieve_by_type()` 方法，可以按类型检索记忆：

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

**测试脚本**: `python test_memory_classification.py`

详细文档请参考: [MEMORY_CLASSIFICATION.md](./MEMORY_CLASSIFICATION.md)

---

## 安装与运行

### 1) 安装

```bash
pip install -r requirements.txt
```

`requirements.txt` 已切换到 `mem0ai>=1.0.0`。

### 2) 环境变量（最小）

```bash
export OPENAI_API_KEY="..."
export CHAT_MODEL="gpt-5"                 # 回复模型

# Mem0（可选；不设置则用 Mem0 默认）
export MEM0_LLM_MODEL="gpt-4.1-nano-2025-04-14"
export MEM0_EMBEDDING_MODEL="text-embedding-3-small"
```

可选环境变量（完整列表）：

| 变量名 | 默认值 | 说明 |
|---|---|---|
| `OPENAI_BASE_URL` | `http://4.155.72.80:10189` | OpenAI API 代理地址 |
| `MEMORY_MODEL` | 同 `MEM0_LLM_MODEL` | `MEM0_LLM_MODEL` 的别名后备 |
| `VERBOSE` | `0` | 设为 `1` 开启详细日志 |
| `DEBUG` | `0` | 设为 `1` 开启调试模式 |
| `CONSOLIDATE_EVERY` | `10` | 每多少轮触发一次巩固（测试时可设为 `1`） |
| `WORKING_MEMORY_MAX_TURNS` | `10` | 工作记忆保留的最大对话轮数 |
| `MEM0_TOP_K` | `8` | Mem0 语义检索返回条数 |
| `MEM0_CORE_TOP_K` | `12` | Mem0 核心记忆检索返回条数 |
| `DATA_DIR` | `~/.mem_agent_demo` | 数据存储目录 |
| `SQLITE_PATH` | `~/.mem_agent_demo/memory.db` | SQLite 数据库路径 |
| `MEM0_ENABLE_GRAPH` | `0` | 设为 `1` 启用 Graph Memory |
| `MEM0_VERSION` | `v1.1` | Mem0 版本标识 |
| `RESPONDER` | `openai` | 回复器类型（`openai` 或 `naive`） |
| `USER_ID` | `demo_user` | CLI 默认用户 ID |

你也可以直接提供 Mem0 的完整配置文件（推荐生产/联调）：

```bash
export MEM0_CONFIG_FILE="./config.yaml"
```

Mem0 OSS 的初始化与配置方式参考官方文档：
- `pip install mem0ai` + `from mem0 import Memory; m = Memory(); m.add(...); m.search(...)`
- `Memory.from_config_file("config.yaml")` / `Memory.from_config(...)`

### 3) CLI 对话

```bash
python -m scripts.cli_chat
```

命令：
- `:dump` 输出当前用户的记忆快照（包含 mem0_all 列表，便于核对 Mem0 内部条目）
- `:consolidate` 手动触发记忆巩固（不等 N 轮）
- `:reset` 清空该用户的 Working + Mem0 长期记忆
- `:exit` 退出

### 4) 固定对话脚本（用于验证抽取/检索）

```bash
export RESPONDER=naive
python -m scripts.simulate_mem0_local
```

说明：Mem0 需要 LLM 才能抽取/合并 facts。默认使用 OpenAI（需 `OPENAI_API_KEY`），或在 `MEM0_CONFIG_FILE` 中指定本地/其他 provider。

### 5) FastAPI（接入 APP）

```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Endpoints：
- `POST /chat` body: `{ "user_id": "u1", "message": "..." }`
- `GET /memory/{user_id}`：调试快照
- `POST /memory/{user_id}/reset`：清空记忆
- `DELETE /memory/{user_id}/mem/{memory_id}`：删除某条 Mem0 记忆（id 形如 `mem_...`）

（仍保留 semantic/episodic/triple 的 delete 路由作为兼容别名，但它们现在同样接受 Mem0 的 memory_id。）

---

## “每 10 轮异步巩固”如何实现

在 `agent/agent.py`：
- 每轮先调用 `MemoryManager.retrieve()`：
  - 取 Working Memory 最近 N 轮原文
  - 调用 Mem0 `search()`（当前 query）+ 一个“core 泛化 query”，保证 Core/Profile/偏好也能被拉回
  - 将检索结果解析为 Core/Episodic/Semantic/Triples 视图并注入 system

- 当用户轮数达到 `CONSOLIDATE_EVERY`（默认 10）：
  - 后台线程把最近 N 轮 transcript 交由 LLM 自行抽取分类后逐条存入 Mem0
  - 巩固代码实现了自己的去重逻辑：同前缀的旧记忆会被 UPDATE，新记忆会被 ADD

---

## 如何验证记忆模块

1) 抽取是否生效
- 连续对话 10 轮触发巩固后，用 `:dump` 看 `mem0_all` 中是否出现形如 `CORE_*`、`MINDFULNESS_*`、`EPISODIC_*`、`SEMANTIC_*`、`TRIPLE:*` 的条目。

2) 检索是否命中
- 追问与记忆相关的问题（例如“我周一焦虑的触发是什么？”）
- 查看回复是否引用了 `Memory Context` 中的内容

3) 更新/删除
- 直接调用 DELETE 接口删除某条 mem0 id，再 `:dump` 确认消失
- 让用户“更正”偏好/压力源，观察巩固后旧条目是否被 Mem0 更新/替换（依赖 update prompt 规则）

---

## 迁移注意点

1) Mem0 的 filters 参数在不同版本/平台（OSS vs Platform）存在差异，本 Demo 的 `mem0_backend.py` 做了兼容处理（优先 `user_id=...`，失败则退回 `filters={"user_id": ...}`）。

2) Mem0 默认会自行管理向量库与历史库（例如 Qdrant 本地目录、SQLite history 等）。你们生产环境通常需要显式配置 vector store / reranker / graph store（建议走 `MEM0_CONFIG_FILE`）。
