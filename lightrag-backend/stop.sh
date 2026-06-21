#!/usr/bin/env bash
# 停止 FedComply 后端容器
set -euo pipefail
cd "$(dirname "$0")"
echo "▶ 停止后端容器..."
docker compose down
echo "✓ 已停止。(Ollama 仍在后台运行；如需关闭可执行: pkill ollama)"
