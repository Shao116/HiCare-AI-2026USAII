#!/usr/bin/env bash
# =============================================================================
# FedComply — 一键启动脚本 (macOS)
# 用法:  双击运行，或在终端执行  ./start.sh
# 作用:  自动准备 Ollama (含模型) + Docker，构建并启动后端，最后打开浏览器。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

LLM_MODEL="llama3.1"
EMBED_MODEL="mxbai-embed-large"
APP_URL="http://localhost:8000"

say()  { printf "\033[1;36m▶ %s\033[0m\n" "$*"; }
ok()   { printf "\033[1;32m✓ %s\033[0m\n" "$*"; }
warn() { printf "\033[1;33m! %s\033[0m\n" "$*"; }
die()  { printf "\033[1;31m✗ %s\033[0m\n" "$*"; exit 1; }

# ---------------------------------------------------------------------------
# 1) Ollama —— 必须运行，且具备所需模型
# ---------------------------------------------------------------------------
say "检查 Ollama..."
command -v ollama >/dev/null 2>&1 || die "未安装 Ollama。请先安装: https://ollama.com/download"

# 加速参数 (几乎无损准确率):
#   FLASH_ATTENTION  更快的注意力内核 (提速、省显存)
#   KV_CACHE_TYPE    KV 缓存 q8 量化 (省显存、近乎无损)
#   KEEP_ALIVE       模型常驻内存，避免每次调用反复加载 (省掉 ~20s 卡顿)
#   NUM_PARALLEL     允许并发请求 (多块文档时尽量利用 GPU 空隙)
# 注意: OLLAMA_HOST 必须是 0.0.0.0，否则 Docker 容器经 host.docker.internal 连不上!
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0
export OLLAMA_KEEP_ALIVE=-1
export OLLAMA_NUM_PARALLEL=4

# 为确保上述加速参数 + 0.0.0.0 绑定生效，(重)启动 ollama serve。
if curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
  warn "Ollama 已在运行 —— 重启以应用加速参数并绑定 0.0.0.0 (容器可达)..."
  pkill -x ollama 2>/dev/null || true
  sleep 2
fi
say "启动 Ollama (加速参数 + 绑定 0.0.0.0)..."
nohup env OLLAMA_HOST=0.0.0.0:11434 ollama serve >/tmp/ollama.log 2>&1 &
for i in $(seq 1 30); do
  curl -s http://localhost:11434/api/tags >/dev/null 2>&1 && break
  sleep 1
done
curl -s http://localhost:11434/api/tags >/dev/null 2>&1 || die "无法连接到 Ollama (端口 11434)。"
ok "Ollama 已就绪 (加速模式, 绑定 0.0.0.0)"

for m in "$LLM_MODEL" "$EMBED_MODEL"; do
  if ! ollama list 2>/dev/null | awk '{print $1}' | grep -q "^${m}\(:latest\)\?$"; then
    say "拉取模型 $m (首次可能较久)..."
    ollama pull "$m"
  fi
  ok "模型可用: $m"
done

# ---------------------------------------------------------------------------
# 2) Docker —— 守护进程必须运行
# ---------------------------------------------------------------------------
say "检查 Docker..."
command -v docker >/dev/null 2>&1 || die "未安装 Docker Desktop。请先安装: https://www.docker.com/products/docker-desktop/"

if ! docker info >/dev/null 2>&1; then
  say "Docker 未运行，正在启动 Docker Desktop..."
  open -a Docker || die "无法启动 Docker Desktop。"
  for i in $(seq 1 90); do
    docker info >/dev/null 2>&1 && break
    sleep 2
  done
fi
docker info >/dev/null 2>&1 || die "Docker 守护进程未就绪。"
ok "Docker 已就绪"

# ---------------------------------------------------------------------------
# 3) 构建并启动后端容器
# ---------------------------------------------------------------------------
say "构建并启动后端容器 (docker compose up --build)..."
docker compose up --build -d

say "等待服务就绪..."
for i in $(seq 1 60); do
  code=$(curl -s -o /dev/null -w "%{http_code}" "$APP_URL/" || true)
  [ "$code" = "200" ] && break
  sleep 2
done
[ "$(curl -s -o /dev/null -w "%{http_code}" "$APP_URL/" || true)" = "200" ] \
  || die "服务未在预期时间内就绪，请查看日志: docker compose logs -f"

ok "后端已启动: $APP_URL"

# ---------------------------------------------------------------------------
# 4) 打开浏览器
# ---------------------------------------------------------------------------
open "$APP_URL" || true
echo
ok "全部就绪！应用已在浏览器打开 -> $APP_URL"
echo   "   查看日志:  docker compose logs -f"
echo   "   停止应用:  ./stop.sh   (或 docker compose down)"
