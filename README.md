# AI Study Agent

一个基于本地大语言模型构建的智能学习助手，采用 **LangGraph** 构建 Agent 执行框架，结合 **Planner 多步骤任务规划、ReAct 工具调用、RAG 知识库检索、长期记忆和 MCP 工具集成**，实现具备任务规划、工具执行、知识检索与上下文管理能力的智能应用。

项目采用 **FastAPI + Vue 3** 实现前后端交互，支持多轮对话、多会话管理、流式输出及 PDF 知识库问答，并通过 Docker 提供容器化部署方案。

## 核心功能

- **多轮对话与多会话管理**：支持连续对话、会话创建、切换、删除、重命名、置顶和搜索。
- **Planner 多步骤任务规划**：将复杂任务拆分为多个步骤，生成执行计划，并跟踪任务进度。
- **ReAct 与 Tool Calling**：根据当前任务动态选择工具，结合工具执行结果推进后续决策。
- **RAG 知识库检索**：支持 PDF 文档加载、文本切分、向量检索和知识问答。
- **Reranker 重排序**：使用 BGE Reranker 对初步检索结果进行相关性排序。
- **长期记忆**：提取、保存和检索用户相关信息，为后续交互提供上下文参考。
- **MCP 工具调用**：通过 Model Context Protocol 接入外部工具，扩展 Agent 的执行能力。
- **异常处理与恢复**：对 Agent 执行过程中的部分异常进行分类处理和恢复。
- **SSE 流式输出**：实时返回 Agent 执行过程中的响应内容，支持停止生成。
- **自动化测试**：使用 pytest 对核心模块和接口进行测试。

## 技术架构

```mermaid
flowchart TB
    USER["用户"] --> FE["Vue 3 前端"]
    FE -->|"Axios / SSE"| API["FastAPI 后端"]
    API --> AGENT["LangGraph Agent"]

    subgraph Agent["Agent 核心能力"]
        AGENT --> EXTRACTOR["Memory Extractor"]
        EXTRACTOR --> SAVE["Memory Save"]
        SAVE --> JSON["JSON 长期记忆"]

        AGENT --> PLANNER["Planner 任务规划"]
        PLANNER --> BRAIN["Brain 决策与路由"]
        BRAIN --> EXECUTOR["Executor 任务执行"]
        EXECUTOR --> JUDGE["Plan Step Judge"]
        JUDGE --> PROGRESS["Plan Progress"]
        PROGRESS --> BRAIN

        EXECUTOR -.->|"异常"| ERROR["Error Handler"]
        ERROR -.->|"重试或兜底"| BRAIN
    end

    EXECUTOR --> LLM["Ollama 本地大模型"]
    EXECUTOR --> RAG["RAG 知识检索"]
    EXECUTOR --> MCP["MCP 工具服务"]

    RAG --> CHROMA["ChromaDB"]
    RAG --> RERANKER["BGE Reranker"]

    API --> SQLITE["SQLite 会话数据"]
    AGENT --> CHECKPOINT["LangGraph Checkpoint"]
```

### Agent 执行流程

```mermaid
flowchart TD
    A["接收用户请求"] --> B["Memory Extractor"]
    B --> C["读取相关长期记忆"]
    C --> D["Planner 生成任务计划"]
    D --> E["Brain 分析当前任务"]
    E --> F["Executor 执行任务"]
    F --> G["调用 LLM / RAG / MCP / Tools"]
    G --> H["获取执行结果"]
    H --> I["Plan Step Judge 步骤验收"]
    I --> J{"当前步骤是否完成？"}
    J -->|"未完成"| E
    J -->|"已完成"| K["Plan Progress 推进计划"]
    K --> L{"计划是否全部完成？"}
    L -->|"否"| E
    L -->|"是"| M["Final Summary 汇总结果"]
    M --> N["返回最终回答"]
```

### 核心技术设计

- **LangGraph**：使用状态图组织 Agent 节点和执行流程，管理多步骤任务及状态流转。
- **Planner**：将复杂问题拆分为可执行步骤，跟踪任务进度，并配合步骤验收机制推进计划。
- **Brain / Executor**：Brain 负责决策与路由，Executor 负责执行具体任务，并将执行结果反馈给 Agent。
- **RAG**：将 PDF 学习资料转换为向量数据，通过 ChromaDB 检索相关知识，并使用 BGE Reranker 优化检索结果。
- **Memory**：结合对话上下文和长期记忆，为 Agent 提供用户相关信息。
- **MCP**：使用 MCP Client 与 MCP Server 交互，实现工具发现和调用。
- **FastAPI**：提供会话管理、聊天和 SSE 流式输出接口。
- **Vue 3**：提供多会话聊天界面，支持 Markdown 渲染和代码高亮。
- **Docker**：使用 Docker Compose 管理项目运行环境及相关服务。

### Memory 与 Checkpoint

项目中的 Memory 和 Checkpoint 分别承担不同职责：

- **Memory（长期记忆）**：负责从用户对话中提取并保存有价值的信息，通过 JSON 文件持久化，在后续交互中为 Agent 提供用户上下文。
- **Checkpoint（执行状态保存）**：使用 LangGraph 的 `MemorySaver` 保存图执行过程中的状态，支持同一运行进程内的状态延续。由于采用内存存储，服务重启后不会保留此前的 Checkpoint 数据。

两者分别解决用户信息管理和 Agent 执行状态管理问题。

## 技术栈

| 分类 | 技术 |
|---|---|
| 开发语言 | Python 3.12、JavaScript |
| 大语言模型 | Ollama、Qwen2 7B |
| Agent 框架 | LangGraph |
| AI 应用协议 | MCP |
| 后端 | FastAPI、Uvicorn |
| 前端 | Vue 3、Vite、Axios |
| RAG | ChromaDB、nomic-embed-text |
| 重排序 | FlagEmbedding、BGE Reranker Base |
| 深度学习 | PyTorch |
| 数据存储 | SQLite、JSON |
| 测试 | pytest |
| 部署 | Docker、Docker Compose |

## 项目结构

```text
ai-study-agent/
├── agent/
│   ├── brain.py
│   ├── error_handler.py
│   ├── executor.py
│   ├── graph.py
│   ├── logger.py
│   ├── mcp_client.py
│   ├── memory_extractor.py
│   ├── nodes.py
│   ├── planner.py
│   ├── router.py
│   └── state.py
├── rag/
│   ├── embedding.py
│   ├── evaluate_reranker.py
│   ├── hash_utils.py
│   ├── ingest.py
│   ├── loader.py
│   ├── rag_chain.py
│   ├── rebuild_document.py
│   ├── reranker.py
│   ├── retriever.py
│   ├── service.py
│   ├── splitter.py
│   └── vectorstore.py
├── mcp_demo/
│   ├── mcp_agent_demo.py
│   └── mcp_server.py
├── tools/
│   ├── calculator.py
│   └── registry.py
├── tests/
│   ├── unit/
│   └── integration/
├── storage/
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── App.vue
│   │   ├── api.js
│   │   ├── main.js
│   │   └── style.css
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   └── vite.config.js
├── docker/
│   └── Dockerfile
├── data/
├── config.py
├── database.py
├── fastapi_app.py
├── llm.py
├── long_memory.py
├── main.py
├── memory.py
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── .dockerignore
├── .gitignore
├── docker-compose.yml
└── README.md
```

### 主要模块说明

- `agent/`：Agent 决策、状态管理、任务规划、执行、错误恢复与流程编排。
- `rag/`：知识库加载、文本切分、向量化、检索、Reranker 重排与统一 RAG 服务。
- `mcp_demo/`：MCP Server、Client 及工具集成演示。
- `tools/`：工具注册与具体工具实现。
- `tests/`：单元测试和集成测试。
- `storage/`：记忆相关存储模块。
- `frontend/`：Vue 前端应用。
- `docker/`：Docker 镜像构建配置。
- `database.py`：SQLite 数据库及会话持久化相关逻辑。
- `fastapi_app.py`：FastAPI HTTP 服务入口。
- `main.py`：命令行运行入口。
- `config.py`：应用环境配置。

### 本地运行数据说明

以下目录和文件属于本地运行数据，默认不纳入 Git：

- `data/`：本地学习资料。
- `chroma_db/`：ChromaDB 向量数据库运行时数据。
- `instance/`：本地数据库等运行时文件。
- `storage/user_memory.json`：本地个人记忆数据。
- `frontend/node_modules/` 和 `frontend/dist/`：前端依赖及构建产物。

## 本地运行与环境配置

### 环境要求

- Python 3.12
- Node.js 和 npm
- Ollama
- 已下载并配置项目需要使用的本地模型
- 项目运行依赖

使用 GPU 进行 Reranker 推理时，还需要配置对应的 PyTorch CUDA 环境。

### 1. 克隆项目

```bash
git clone https://github.com/Nutri-Express0619/ai-study-agent.git
cd ai-study-agent
```

### 2. 创建 Python 环境

```bash
python -m venv ai-study-agent-env
```

Linux / WSL：

```bash
source ai-study-agent-env/bin/activate
```

安装运行依赖：

```bash
pip install -r requirements.txt
```

开发与测试依赖：

```bash
pip install -r requirements-dev.txt
```

### 3. 配置环境变量

复制配置模板：

```bash
cp .env.example .env
```

根据实际运行环境修改配置。

主要配置项：

| 环境变量 | 说明 |
|---|---|
| `OLLAMA_BASE_URL` | Ollama 服务地址 |
| `OLLAMA_MODEL` | Ollama 模型名称 |
| `LLM_CONNECT_TIMEOUT` | LLM 连接超时时间 |
| `LLM_READ_TIMEOUT` | LLM 读取超时时间 |
| `RERANKER_HOST_PATH` | 宿主机 Reranker 模型目录 |
| `RERANKER_MODEL_PATH` | Reranker 模型加载路径 |
| `RERANKER_DEVICE` | Reranker 运行设备 |

请根据 `.env.example` 中的实际配置项填写环境变量。

### 4. 准备本地模型

安装并启动 Ollama，下载项目使用的模型。

示例：

```bash
ollama pull qwen2:7b-instruct-q4_K_S
```

Reranker 使用 BGE Reranker Base 模型。需要根据本机环境准备对应模型文件，并正确配置模型路径。

### 5. 启动后端

```bash
uvicorn fastapi_app:app --host 0.0.0.0 --port 8000
```

后端 API 文档：

```text
http://localhost:8000/docs
```

OpenAPI：

```text
http://localhost:8000/openapi.json
```

### 6. 启动前端

进入前端目录：

```bash
cd frontend
```

安装依赖：

```bash
npm install
```

启动开发服务器：

```bash
npm run dev
```

Vite 默认开发地址：

```text
http://localhost:5173
```

前端通过 Vite Proxy 与后端 FastAPI 服务进行交互。

### 7. 运行自动化测试

在项目根目录执行：

```bash
pytest -q
```

测试目录：

```text
tests/
├── unit/
└── integration/
```

项目使用 pytest 对 LLM、Planner、Agent 流程、异常恢复、API 及 MCP 等相关模块进行测试。

测试通过数量以实际运行结果为准。

## Docker 容器化部署

项目使用 Docker Compose 管理运行环境，支持容器化运行，并在开发环境中完成 GPU 推理相关验证。

### Docker 相关文件

```text
ai-study-agent/
├── .dockerignore
├── .env.example
├── docker-compose.yml
└── docker/
    └── Dockerfile
```

### 部署前准备

1. 安装 Docker Engine 和 Docker Compose v2。
2. 当前 Docker Compose 配置使用 NVIDIA GPU，需要安装 NVIDIA 驱动和 NVIDIA Container Toolkit，并确保 Docker 能够访问 GPU。
3. 在宿主机安装 Ollama，并下载项目需要的模型。
4. 准备 BGE Reranker Base 模型。
5. 复制 `.env.example` 为 `.env`，根据实际环境修改配置。

```bash
cp .env.example .env
```

需要重点配置：

- `OLLAMA_BASE_URL`：容器能够访问的宿主机 Ollama 地址。
- `OLLAMA_MODEL`：实际使用的 Ollama 模型。
- `RERANKER_HOST_PATH`：宿主机上的 Reranker 模型目录。

注意：Docker 容器中的 `localhost` 指向容器自身，不能直接用它访问宿主机 Ollama。

### Reranker 模型挂载

Docker Compose 使用宿主机目录挂载模型：

```yaml
- ${RERANKER_HOST_PATH:-/home/lzh/models/bge-reranker-base}:/models/bge-reranker-base:ro
```

容器内使用：

```text
RERANKER_MODEL_PATH=/models/bge-reranker-base
```

模型采用只读挂载，避免容器修改宿主机模型文件。

### 启动服务

```bash
docker compose -p ai-study-agent-v2 up -d --build
```

查看容器：

```bash
docker compose -p ai-study-agent-v2 ps
```

查看日志：

```bash
docker compose -p ai-study-agent-v2 logs --tail 100 ai-study-agent
```

持续查看日志：

```bash
docker compose -p ai-study-agent-v2 logs -f ai-study-agent
```

停止服务：

```bash
docker compose -p ai-study-agent-v2 down
```

`down` 不会删除通过宿主机目录挂载的数据。

### Docker API 访问

健康检查：

```bash
curl http://localhost:8001/
```

API 文档：

```text
http://localhost:8001/docs
```

OpenAPI：

```text
http://localhost:8001/openapi.json
```

### Docker GPU 环境验证

此前验证环境：

- WSL2 Ubuntu 24.04
- Docker Engine
- Docker Compose v2
- NVIDIA Container Toolkit
- NVIDIA GeForce RTX 2060
- PyTorch 2.7.1+cu128
- 本地 Ollama 服务

容器内验证结果：

```text
PyTorch: 2.7.1+cu128
CUDA available: True
GPU: NVIDIA GeForce RTX 2060
```

Reranker 模型已成功从宿主机挂载目录加载，并在容器内完成 GPU 推理。

### 已完成的部署验证

| 验证项目 | 结果 |
|---|---|
| Docker 镜像构建 | 已验证 |
| Docker Compose v2 配置 | 已验证 |
| Compose 容器启动 | 已验证 |
| FastAPI 健康检查 | 已验证 |
| API 文档访问 | 已验证 |
| GPU 设备访问 | 已验证 |
| GPU 版 PyTorch | 已验证 |
| Ollama API 连接 | 已验证 |
| Agent 对话 | 已验证 |
| Planner 任务规划 | 已验证 |
| RAG 检索 | 已验证 |
| ChromaDB 数据读取 | 已验证 |
| Reranker 模型加载 | 已验证 |
| Reranker GPU 推理 | 已验证 |
| SQLite 数据持久化 | 已验证 |
| ChromaDB 数据持久化 | 已验证 |
| Memory 文件持久化 | 已验证 |
| Compose 容器重启验证 | 已验证 |

### 数据持久化说明

项目通过 Docker Compose 将宿主机目录挂载到容器：

| 宿主机目录 | 容器目录 | 用途 |
|---|---|---|
| `./instance` | `/app/instance` | SQLite 数据库 |
| `./chroma_db` | `/app/chroma_db` | ChromaDB 向量数据 |
| `./storage` | `/app/storage` | Memory 数据 |
| `./data` | `/app/data` | RAG 原始文档（只读） |
| Reranker 模型目录 | `/models/bge-reranker-base` | 模型文件（只读） |

已通过容器重启验证 SQLite、ChromaDB 和 Memory 数据能够保留。

本项目完成了 Docker 容器化运行和核心功能验证，但这不代表项目已经达到生产环境部署标准。

## 项目文档

- [系统架构设计](docs/architecture/system_architecture.md)
- [Agent 执行流程](docs/architecture/agent_execution_flow.md)

## 项目说明

本项目是一个围绕 AI Agent 应用开发构建的个人实践项目，重点探索本地大语言模型、Agent 架构、任务规划、知识库检索、工具调用和工程化部署等技术。

项目通过逐步实现各个核心模块，将 LLM、RAG、LangGraph、MCP、FastAPI、Vue 3 和 Docker 等技术整合到一个完整的应用中。

项目重点展示以下能力：

- LLM 本地部署与应用开发能力。
- RAG 知识库构建与检索优化能力。
- Agent 架构设计与多步骤任务规划能力。
- LangGraph 状态管理和流程编排能力。
- Tool Calling 与 MCP 工具集成能力。
- FastAPI 服务化与前后端交互能力。
- Docker 容器化部署与 GPU 推理环境配置能力。
- 自动化测试、调试与工程化优化能力。

本项目持续完善中，欢迎交流与讨论。