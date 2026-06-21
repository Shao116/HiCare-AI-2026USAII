# HiCare AI — 2026 USAII

AI-powered benefits intelligence platform built on LightRAG (GraphRAG) + Ollama.

## Project structure

| Path | Description |
|------|-------------|
| `lightrag-backend/` | FastAPI backend, LightRAG engine, web UI |
| `applicant-app/` | Capacitor Android app (HiCare mobile client) |
| `HiCare-AI.apk` | Pre-built Android APK for quick install |

## Quick start (HiCare — port 8080)

**Prerequisites:** [Ollama](https://ollama.com), [Docker Desktop](https://www.docker.com/products/docker-desktop/)

```bash
# 1. Start Ollama and pull models
ollama pull llama3.1
ollama pull mxbai-embed-large

# 2. Build & run HiCare backend (from lightrag-backend/)
docker build -t lightrag-backend-hicare-ai .
docker run -d --name hicare_backend \
  -p 8080:8080 \
  -e OLLAMA_HOST=http://host.docker.internal:11434 \
  -e APP_PORT=8080 \
  -e PHONE_SERVER_URL=http://YOUR_LAN_IP:8080 \
  -e HICARE_WORKING_DIR=./hicare_graph_data \
  -v "$(pwd)/hicare_graph_data:/app/hicare_graph_data" \
  --add-host=host.docker.internal:host-gateway \
  lightrag-backend-hicare-ai

# 3. Open browser
open http://localhost:8080
```

> **Note:** Do not use `./start.sh` if you want HiCare (8080). That script starts the FedComply variant on port 8000.

## Mobile app

Install `HiCare-AI.apk` on Android, or build from `applicant-app/android/`.

Set `PHONE_SERVER_URL` to your machine's LAN IP so the phone can reach the backend.

## Tech stack

- **Backend:** Python, FastAPI, LightRAG, PyMuPDF, Ollama (llama3.1 + mxbai-embed-large)
- **Frontend:** Vanilla HTML/JS (liquid-glass UI)
- **Mobile:** Capacitor + Android
