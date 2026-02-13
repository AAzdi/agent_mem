export OPENAI_BASE_URL="https://cdn.openai-hub.com/v1"
# ⚠️ 安全提醒：请勿在版本控制中提交真实 API Key，建议使用 .env 文件或环境变量管理
export OPENAI_API_KEY="${OPENAI_API_KEY:?请设置 OPENAI_API_KEY 环境变量}"
export VERBOSE=1

# Consolidate memory every N turns (default: 10)
# Set to 1 to consolidate after each turn (useful for testing)
export CONSOLIDATE_EVERY=1

python -m scripts.cli_chat