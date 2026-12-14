# AI Study Agent

一个基于本地大语言模型构建的 AI 学习助手，集成 **LangGraph Agent、Planner 多步骤任务规划、RAG 知识库检索、长期记忆、MCP 工具调用** 等能力，并通过 **FastAPI + Vue 3** 提供交互界面。

项目围绕 Agent 的任务规划、工具执行、知识检索和记忆管理展开，支持多步骤任务处理、PDF 知识库问答以及本地模型调用。

## 核心功能

- **多轮对话与多会话管理**：支持连续对话和不同会话之间的切换。
- **流式输出**：通过 SSE 实时返回 Agent 的执行结果。
- **Planner 任务规划**：将复杂任务拆分为多个步骤，按计划逐步执行并跟踪进度。
- **ReAct 与 Tool Calling**：根据任务需求选择工具，并结合工具返回结果继续推理。
- **RAG 知识库**：支持 PDF 文档加载、文本切分、向量检索和知识问答。
- **Reranker 重排序**：使用 BGE Reranker 对初步检索结果进行相关性排序。
- **长期记忆**：提取并保存对话中的用户信息，在后续交互中提供上下文参考。
- **MCP 工具调用**：支持通过 Model Context Protocol 接入外部工具。
- **异常恢复**：对 Agent 执行过程中的部分异常进行分类处理和恢复。
- **自动化测试**：使用 pytest 对 API、数据库、Planner、RAG、Memory 和异常恢复等模块进行测试。

## 技术栈

| 模块 | 技术 |
|---|---|
| 后端 | Python、FastAPI、Uvicorn |
| Agent 编排 | LangGraph |
| 大语言模型 | Ollama、Qwen 系列本地模型 |
| 工具调用 | Tool Calling、MCP |
| 前端 | Vue 3、Vite、Axios |
| 知识库 | ChromaDB、Embedding、RAG |
| 重排序 | FlagEmbedding、BGE Reranker |
| 数据持久化 | SQLite、JSON |
| 测试 | pytest |
| 容器化 | Docker、Docker Compose |

## 系统架构

```mermaid
flowchart TB
    USER["用户"] --> FE["Vue 3 前端"]
    FE -->|"Axios / SSE"| API["FastAPI"]
    API --> AGENT["LangGraph Agent"]

    AGENT --> MEMORY["Memory"]
    AGENT --> PLANNER["Planner"]
    PLANNER --> BRAIN["Brain"]
    BRAIN --> EXECUTOR["Executor"]

    EXECUTOR --> RAG["RAG 检索"]
    EXECUTOR --> MCP["MCP 工具"]
    EXECUTOR --> LLM["Ollama 本地模型"]

    RAG --> VECTOR["ChromaDB"]
    RAG --> RERANKER["BGE Reranker"]

    API --> DB["SQLite"]
    AGENT --> CHECKPOINT["LangGraph Checkpoint"]
```

说明：当前使用 LangGraph `MemorySaver` 作为 Checkpointer，Checkpoint 数据保存在进程内，程序重启后不会保留。

详细系统架构：

- [系统架构说明](docs/architecture/system_architecture.md)

## Agent 执行流程

Agent 使用 LangGraph 组织执行流程，主要包括：

1. 接收用户请求并整理相关上下文。
2. 提取和处理对话中的记忆信息。
3. Planner 判断任务是否需要拆分，并生成执行计划。
4. Brain 分析当前任务，决定下一步执行策略。
5. Executor 调用 LLM、RAG 或 MCP 工具。
6. 根据执行结果判断当前步骤是否完成，并更新计划进度。
7. 根据任务状态继续执行后续步骤，最终汇总结果。

详细执行流程：

- [Agent 执行流程图](docs/architecture/agent_execution_flow.md)

## 项目结构

```text
ai-study-agent/
├── agent/                  # LangGraph Agent 核心逻辑
│   ├── brain.py
│   ├── executor.py
│   ├── graph.py
│   ├── planner.py
│   ├── nodes.py
│   ├── router.py
│   ├── state.py
│   ├── memory_extractor.py
│   ├── mcp_client.py
│   ├── error_handler.py
│   └── logger.py
│
├── rag/                    # RAG 知识库模块
│   ├── embedding.py
│   ├── ingest.py
│   ├── loader.py
│   ├── rag_chain.py
│   ├── reranker.py
│   ├── retriever.py
│   ├── service.py
│   ├── splitter.py
│   └── vectorstore.py
│
├── frontend/               # Vue 3 前端
│
├── tools/                  # Agent 工具
├── mcp_demo/               # MCP 示例
├── tests/                  # 自动化测试
│   ├── unit/
│   └── integration/
│
├── docs/
│   └── architecture/       # 架构与执行流程文档
│
├── storage/                # 本地记忆数据
├── data/                   # 本地知识库文档
├── docker/                 # Docker 构建文件
│
├── config.py               # 项目配置
├── database.py             # 数据库相关逻辑
├── fastapi_app.py          # FastAPI 应用入口
├── llm.py                  # LLM 调用封装
├── memory.py               # 记忆管理
├── long_memory.py          # 长期记忆
├── requirements.txt        # 项目依赖
├── requirements-dev.txt    # 开发与测试依赖
├── docker-compose.yml
└── README.md
```

## 环境要求

- Python 3.12
- Node.js 和 npm
- Ollama
- Docker 和 Docker Compose（可选）
- 本地 BGE Reranker 模型（启用重排序时需要）

项目默认使用 Ollama 提供本地大语言模型服务。请提前安装 Ollama，并准备项目配置所需的模型。

## 本地运行

### 1. 克隆项目

```bash
git clone <your-repository-url>
cd ai-study-agent
```

### 2. 配置 Python 环境

```bash
python -m venv ai-study-agent-env
source ai-study-agent-env/bin/activate

pip install -r requirements-dev.txt
```

### 3. 配置环境变量

复制环境变量模板：

```bash
cp .env.example .env
```

根据本机环境修改 `.env`：

```env
OLLAMA_BASE_URL=http://YOUR_OLLAMA_HOST:11434
OLLAMA_MODEL=your_ollama_model

LLM_CONNECT_TIMEOUT=10
LLM_READ_TIMEOUT=120

RERANKER_HOST_PATH=/your/path/to/bge-reranker-base
RERANKER_MODEL_PATH=/your/path/to/bge-reranker-base
RERANKER_DEVICE=cuda
```

说明：

- `OLLAMA_BASE_URL`：Ollama 服务地址。
- `OLLAMA_MODEL`：使用的模型名称。
- `RERANKER_HOST_PATH`：本机 BGE Reranker 模型目录。
- `RERANKER_MODEL_PATH`：Reranker 模型加载路径，本机运行时指向本机模型目录。
- `RERANKER_DEVICE`：模型运行设备，按实际环境配置。

请根据自己的运行环境修改配置，不要将 `.env` 或个人模型路径等敏感信息提交到 GitHub。

本机直接运行时，`RERANKER_MODEL_PATH` 指向宿主机上的模型目录。

使用 Docker Compose 部署时，通过 `RERANKER_HOST_PATH` 指定宿主机模型目录，Compose 会将其挂载到容器内的 `/models/bge-reranker-base`，并覆盖容器内的 `RERANKER_MODEL_PATH`。

### 4. 启动后端

在项目根目录执行：

```bash
uvicorn fastapi_app:app --host 0.0.0.0 --port 8000 --reload
```

后端默认监听：

```text
http://127.0.0.1:8000
```

### 5. 启动前端

打开另一个终端：

```bash
cd frontend
npm install
npm run dev
```

前端默认访问地址：

```text
http://localhost:5173
```

前端通过 Vite Proxy 将 `/api` 请求转发到 `http://127.0.0.1:8000`。

## Docker 部署

项目提供 Dockerfile 和 Docker Compose 配置。

当前 Compose 配置使用 GPU 运行环境，需要宿主机具备相应的 NVIDIA 驱动和 NVIDIA Container Toolkit。

启动：

```bash
docker compose up -d --build
```

查看容器状态：

```bash
docker compose ps
```

查看运行日志：

```bash
docker compose logs -f ai-study-agent
```

停止服务：

```bash
docker compose down
```

当前 Compose 配置将宿主机 `8001` 端口映射到容器 `8000` 端口：

```text
http://localhost:8001
```

部署前请确认：

- `.env` 中的 Ollama 地址能够从容器内部访问。
- `RERANKER_HOST_PATH` 指向宿主机上实际存在的模型目录。
- NVIDIA GPU 运行环境已经正确配置。
- SQLite、ChromaDB 和 Memory 等运行数据目录具有正确的读写权限。

## 自动化测试

项目使用 pytest 编写单元测试和集成测试，覆盖：

- FastAPI 接口与数据库
- LLM 调用
- Planner 任务规划
- LangGraph 执行流程
- RAG 检索
- Memory 保存与恢复
- 异常处理与恢复
- MCP 集成

安装开发依赖：

```bash
pip install -r requirements-dev.txt
```

运行全部测试：

```bash
pytest -q
```

```

## 项目文档

| 文档 | 说明 |
|---|---|
| [系统架构](docs/architecture/system_architecture.md) | 项目模块组成与系统架构 |
| [Agent 执行流程](docs/architecture/agent_execution_flow.md) | LangGraph Agent 内部执行流程 |

## 项目说明

本项目是一个持续迭代的个人工程实践项目，重点在于将 LLM、RAG、Tool Calling、Memory 和 LangGraph 等技术整合到一个完整的 Agent 应用中。

项目的设计重点不仅是调用大语言模型生成回答，也包括任务规划、工具执行、上下文管理、结果反馈和异常恢复等完整流程。