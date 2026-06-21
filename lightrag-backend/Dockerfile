FROM python:3.10-slim

# 设置工作目录
WORKDIR /app

# 安装必要的系统库 (LightRAG 的底层图形库可能需要)
RUN apt-get update && apt-get install -y gcc g++ && rm -rf /var/lib/apt/lists/*

# 复制依赖文件并安装
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 把你的代码全复制进去
COPY . .

# 暴露 API 端口
EXPOSE 8000

# 启动 FastAPI 服务 (REST API + 前端静态页)
# 使用标准 asyncio 事件循环 (而非 uvloop)，以便 nest_asyncio 正常打补丁、
# 兼容 LightRAG 内部的嵌套事件循环调用。
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--loop", "asyncio"]