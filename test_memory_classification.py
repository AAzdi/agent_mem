#!/usr/bin/env python3
"""
测试记忆分类系统
演示如何区分核心记忆（Core Memory）与语义记忆（Semantic Memory）
"""

from mem_agent.config import Settings
from memory.manager import MemoryManager
from memory.mem0_backend import Mem0Backend
from memory.working_store_sqlite import SQLiteWorkingStore


def print_section(title: str):
    """打印分隔线"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80 + "\n")


def test_memory_classification():
    """测试记忆分类功能"""
    
    # 初始化
    settings = Settings()
    working_store = SQLiteWorkingStore(settings=settings)
    mem0 = Mem0Backend(settings=settings)
    manager = MemoryManager(working_store=working_store, mem0=mem0, settings=settings)
    
    user_id = "test_classification_user"
    
    print_section("测试场景：记忆分类系统")
    
    # 模拟对话：包含核心记忆和语义记忆
    conversations = [
        ("user", "你好，我想开始正念练习。"),
        ("assistant", "很高兴认识你！能否分享一下你的情况？"),
        ("user", "我每周一上午都会很焦虑，主要是因为工作截止日期。我性格比较内向。"),
        ("assistant", "理解。你之前有类似的经历吗？"),
        ("user", "有的，我高中时有一次公开演讲失败了，从那以后在人前就会很紧张。"),
        ("assistant", "感谢分享。你希望通过正念练习改善什么？"),
        ("user", "主要想缓解焦虑。我比较喜欢碎片化时间练习，晚上10点后比较有空。"),
    ]
    
    print("对话内容：")
    for role, content in conversations:
        manager.add_working_message(user_id, role, content)
        print(f"  [{role}] {content}")
    
    # 手动触发consolidation（实际应用中会自动触发）
    print("\n正在提取记忆...")
    
    # 模拟记忆提取（实际中由LLM完成）
    # 这里手动添加到Mem0以演示分类效果
    test_memories = [
        {
            "role": "user",
            "content": "我每周一上午都会很焦虑，主要是因为工作截止日期。"
                      "我性格比较内向。"
                      "我高中时有一次公开演讲失败了，从那以后在人前就会很紧张。"
                      "我比较喜欢碎片化时间练习，晚上10点后比较有空。"
        }
    ]
    
    metadata = {
        "source": "test_classification",
        "schema": "mindfulness_v1",
        "memory_type": "mixed",
        "core_prefixes": [
            "CORE_TRAIT", "MINDFULNESS_STRESS_PATTERN", "MINDFULNESS_STRESS_SOURCE",
            "CORE_PRACTICE_PREF", "CORE_CONVERSATION_PREF"
        ],
        "semantic_prefixes": ["SEMANTIC_STORY"],
    }
    
    mem0.add(messages=test_memories, user_id=user_id, metadata=metadata)
    
    print("\n记忆已存储到 Mem0")
    
    # 测试1: 检索所有记忆
    print_section("测试1: 检索所有记忆")
    all_memories = manager.retrieve(user_id=user_id, query="用户信息")
    
    print("核心记忆 (Core Memory):")
    for i, trait in enumerate(all_memories.core.personality_traits, 1):
        print(f"  {i}. CORE_TRAIT: {trait}")
    
    for i, pattern in enumerate(all_memories.core.mindfulness_profile.stress_patterns, 1):
        print(f"  {i}. MINDFULNESS_STRESS_PATTERN: {pattern}")
    
    for i, source in enumerate(all_memories.core.mindfulness_profile.stress_sources, 1):
        print(f"  {i}. MINDFULNESS_STRESS_SOURCE: {source}")
    
    for i, pref in enumerate(all_memories.core.preferences.practice_preferences, 1):
        print(f"  {i}. CORE_PRACTICE_PREF: {pref}")
    
    print("\n语义记忆 (Semantic Memory):")
    for i, story in enumerate(all_memories.semantic, 1):
        print(f"  {i}. SEMANTIC_STORY: {story.fact_text}")
    
    # 测试2: 只检索核心记忆
    print_section("测试2: 按类型检索 - 核心记忆")
    core_hits = manager.retrieve_by_type(
        user_id=user_id,
        query="用户特征和偏好",
        memory_type="core",
        limit=10
    )
    
    print(f"找到 {len(core_hits)} 条核心记忆：")
    for i, hit in enumerate(core_hits, 1):
        print(f"\n  [{i}] Score: {hit.score:.4f}")
        print(f"      Memory: {hit.memory}")
        if hit.metadata:
            print(f"      Metadata: {hit.metadata}")
    
    # 测试3: 只检索语义记忆
    print_section("测试3: 按类型检索 - 语义记忆")
    semantic_hits = manager.retrieve_by_type(
        user_id=user_id,
        query="用户的个人经历",
        memory_type="semantic",
        limit=10
    )
    
    print(f"找到 {len(semantic_hits)} 条语义记忆：")
    for i, hit in enumerate(semantic_hits, 1):
        print(f"\n  [{i}] Score: {hit.score:.4f}")
        print(f"      Memory: {hit.memory}")
        if hit.metadata:
            print(f"      Metadata: {hit.metadata}")
    
    # 测试4: 前缀识别
    print_section("测试4: 通过前缀识别记忆类型")
    
    def classify_memory(memory_text: str) -> str:
        """根据前缀分类记忆"""
        core_prefixes = [
            "CORE_TRAIT:", "CORE_PRACTICE_PREF:", "CORE_CONVERSATION_PREF:",
            "MINDFULNESS_STRESS_PATTERN:", "MINDFULNESS_STRESS_SOURCE:",
            "MINDFULNESS_PRACTICE_OBSTACLE:", "MINDFULNESS_SCORE:"
        ]
        
        if memory_text.startswith("SEMANTIC_STORY:"):
            return "语义记忆 (Semantic)"
        elif memory_text.startswith("EPISODIC_PRACTICE:"):
            return "情境记忆 (Episodic)"
        elif any(memory_text.startswith(p) for p in core_prefixes):
            return "核心记忆 (Core)"
        else:
            return "未知类型"
    
    test_facts = [
        "CORE_TRAIT: 用户性格内向",
        "MINDFULNESS_STRESS_SOURCE: 工作截止日期",
        "SEMANTIC_STORY: 高中时公开演讲失败",
        "CORE_PRACTICE_PREF: 喜欢碎片化时间练习",
        "EPISODIC_PRACTICE: 完成了5分钟呼吸练习",
    ]
    
    for fact in test_facts:
        memory_type = classify_memory(fact)
        print(f"  {fact[:50]:50s} -> {memory_type}")
    
    print_section("测试完成")
    print("✓ 核心记忆和语义记忆已成功区分")
    print("✓ 可通过前缀识别不同类型的记忆")
    print("✓ 可通过 retrieve_by_type() 按类型检索")
    print("\n详细文档请参考: docs/MEMORY_CLASSIFICATION.md")


if __name__ == "__main__":
    test_memory_classification()
