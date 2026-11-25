# AI Study Agent

基于本地大语言模型 **Ollama** 构建的个人 AI 学习助手，集成长期记忆、RAG 知识库、Tool Calling、LangGraph、MCP 和 FastAPI，并通过 Docker 实现容器化运行。

项目以 Python 为主要开发语言，通过循序渐进的工程实践，从基础 LLM 调用逐步构建具备任务规划、工具执行、知识检索和记忆管理能力的 AI Agent。

## 1. 项目目标

本项目旨在构建一个可持续扩展的 AI 学习助手，重点实践 AI 应用开发中的核心技术：

- 掌握大语言模型 API 调用与 Prompt 设计。
- 实现短期对话记忆和长期用户记忆。
- 构建基于 PDF 文档的 RAG 知识库。
- 实现 Tool Calling 和 Agent 自主决策。
- 使用 LangGraph 管理 Agent 状态和执行流程。
- 使用 MCP 接入标准化工具与外部能力。
- 使用 FastAPI 提供 HTTP 接口。
- 使用 Docker 实现容器化部署。
- 实践自动化测试、异常处理、日志管理和工程化优化。
- 为后续前端开发、GitHub 展示和简历项目包装打下基础。

## 2. 技术栈

| 技术                  | 主要用途             |
| ------------------- | ---------------- |
| Python 3.12         | 核心开发语言           |
| Ollama              | 本地大模型服务          |
| Qwen2 7B            | 对话、推理和工具决策       |
| nomic-embed-text    | 文本向量化            |
| PyTorch             | 深度学习推理           |
| FlagEmbedding       | Reranker 模型加载与推理 |
| BGE Reranker Base   | 检索结果相关性重排        |
| Requests / HTTP API | 与模型服务通信          |
| JSON                | 长期记忆持久化          |
| ChromaDB            | 向量数据库            |
| RAG                 | 外部知识检索与增强生成      |
| Tool Calling        | 根据任务选择并调用工具      |
| LangGraph           | Agent 状态图与流程控制   |
| MCP                 | 标准化工具发现与调用       |
| FastAPI             | HTTP API 服务      |
| Uvicorn             | ASGI 服务运行        |
| pytest              | 自动化测试            |
| Docker              | 应用容器化            |
| Docker Compose      | 容器编排配置           |

## 3. 学习路线与总体进度

```text
Python 基础
    ↓
LLM API 调用                       ✅
    ↓
短期 Memory / 长期 Memory          ✅
    ↓
System Prompt                      ✅
    ↓
Tool Calling                       ✅
    ↓
RAG 知识库                          ✅
    ↓
Agent 基础架构                      ✅
    ↓
LangGraph 状态图                    ✅
    ↓
MCP 工具集成                        ✅
    ↓
Planner 多步骤任务规划               ✅
    ↓
FastAPI 服务化                      ✅
    ↓
Docker 容器化与功能验证               ✅
    ↓
工程化完善                          🔄
    ↓
前端开发                            🔜
    ↓
GitHub 项目包装与求职准备             🔜
```

**当前进度说明：**

核心 Agent 功能、RAG、MCP、FastAPI 和 Docker 容器运行已经完成基础实现与测试。近期重点完成了 RAG 检索质量优化、Reranker 集成、测试结构整理、依赖管理和整改后的 Docker 回归验证。

项目仍有进一步完善空间，目前不以生产环境就绪为目标。

---

## 4. Phase 1：LLM 基础调用 ✅

### 学习内容

- Ollama 本地大模型部署与调用。
- Python HTTP 请求。
- LLM API 请求与响应流程。
- JSON 数据解析。
- `.env` 环境变量配置。

### 已实现功能

- Python 连接 Ollama。
- 调用 `qwen2:7b-instruct-q4_K_S`。
- 接收用户输入。
- 获取并输出模型回答。

### 核心流程

```text
用户输入
   ↓
Python
   ↓
Ollama API
   ↓
本地大语言模型
   ↓
返回模型回答
```

### 核心理解

大语言模型通过 API 接收请求并返回结构化响应。应用程序负责请求构造、参数配置和结果处理。

---

## 5. Phase 2：Memory 记忆系统 ✅

### 5.1 短期记忆

**学习内容**

- LLM 的无状态特性。
- `system`、`user` 和 `assistant` 消息角色。
- 多轮对话上下文管理。

**已实现能力**

- 保存聊天历史。
- 进行多轮对话。
- 将历史消息重新传递给模型。

**核心原理**

短期记忆主要依靠保存对话历史，并在后续请求中提供相关上下文。

### 5.2 长期记忆

**学习内容**

- 长期用户信息提取。
- Memory Extractor 设计。
- 用户画像管理。
- JSON 文件持久化。

**已实现能力**

- 新增记忆。
- 更新记忆。
- 删除记忆。
- 查询用户记忆。
- 将用户偏好、兴趣和学习目标保存在本地文件中。

**核心流程**

```text
用户消息
   ↓
Memory Extractor
   ↓
判断是否需要保存记忆
   ↓
Memory Save
   ↓
JSON 文件持久化
```

**核心理解**

短期记忆关注当前对话上下文，长期记忆关注跨对话保留的用户信息。二者通过 Agent 流程协同使用。

---

## 6. Phase 3：System Prompt ✅

### 学习内容

- System Prompt 的作用。
- Prompt 结构与设计。
- 对模型行为进行约束。
- 指定输出格式与回答边界。

### 已实现能力

- 定义 AI 助手身份。
- 设置回答规则。
- 约束输出格式。
- 限制无关回答。

### 核心理解

System Prompt 用于引导模型遵循指定的行为规则，但不能保证模型始终正确，也不能代替程序层面的校验。

---

## 7. Phase 4：Tool Calling 工具调用 ✅

### 学习内容

- Function Calling 原理。
- 工具注册与参数定义。
- LLM 生成工具调用请求。
- Python 执行实际业务逻辑。

### 已实现工具

- `calculator`：计算工具。

项目后续还通过 MCP 接入了其他工具能力。

### 工具调用流程

```text
用户提出问题
     ↓
LLM 判断是否需要工具
     ↓
生成工具名称和参数
     ↓
Python 执行对应函数
     ↓
返回执行结果
     ↓
LLM 组织最终回答
```

### 核心理解

LLM 负责理解需求、选择工具和生成参数；程序负责执行真实逻辑、处理异常并返回结果。

**Tool Calling 是 Agent 的一项能力，但 Tool Calling 本身不等于完整的 Agent。**

---

## 8. Phase 5：RAG 知识库与检索优化 ✅

### 学习内容

- PDF 文档加载。
- 文本提取与切分。
- Embedding 向量化。
- ChromaDB 持久化存储。
- Retriever 检索。
- Reranker 相关性重排。
- 基于检索结果生成回答。

### 已实现组件

```text
rag/
├── loader.py
├── splitter.py
├── embedding.py
├── vectorstore.py
├── hash_utils.py
├── ingest.py
├── retriever.py
├── reranker.py
├── service.py
├── rag_chain.py
├── rebuild_document.py
└── evaluate_reranker.py
```

### RAG 工作流程

**离线建库**

```text
PDF 文档
   ↓
加载与文本提取
   ↓
文本切分 Chunking
   ↓
Embedding 向量化
   ↓
ChromaDB 持久化存储
```

**在线检索与问答**

```text
用户问题
   ↓
问题向量化
   ↓
ChromaDB 向量召回
   ↓
获取候选文本片段
   ↓
Reranker 相关性重排
   ↓
选取排名靠前的结果
   ↓
构造上下文 Prompt
   ↓
LLM 生成回答
```

### 已实现能力

- PDF 知识库。
- 文本切分。
- 文本向量化。
- ChromaDB 持久化。
- PDF 内容增量更新。
- PDF 内容变化检测。
- 结构化检索结果。
- 向量召回与 Reranker 重排。
- RAG 问答链路。
- 统一 RAG 检索服务。
- 通过 MCP 工具调用知识库检索能力。

### Reranker 检索优化

项目使用 `FlagEmbedding` 加载 BGE Reranker Base 模型。

Reranker 的作用是对向量数据库召回的候选文本进行相关性评分，再按照评分重新排序，从而提高最终交给 LLM 的上下文质量。

当前检索流程：

1. ChromaDB 召回最多 20 个候选结果。
2. Reranker 对问题与候选文本进行相关性评分。
3. 根据重排结果返回 `top_k` 条文本。

已完成 Reranker 效果测试，并在 Docker GPU 环境中验证模型加载和推理。

### 统一 RAG 服务

项目通过 `rag/service.py` 提供统一检索入口：

```python
retrieve_knowledge(query, top_k=5)
```

Agent、MCP 和其他调用方通过统一服务使用知识库，避免各自重复实现检索逻辑。

### 核心理解

RAG 通过检索外部资料，为 LLM 提供与当前问题有关的上下文。Reranker 进一步优化候选资料的排序，但最终答案质量仍取决于检索质量、上下文完整性以及模型对资料的使用情况。

---

## 9. Phase 6：Agent 基础架构 ✅

### 学习内容

- Agent 的核心思想。
- Think–Act–Observe 循环。
- Brain 决策。
- Executor 执行。
- Router 流程控制。
- 多步骤执行与终止条件。

### 已实现能力

Agent 可以根据问题选择不同的行动：

- `rag`：知识库检索。
- `tool`：工具调用。
- `mcp`：MCP 工具执行。
- `memory`：记忆相关操作。
- `chat`：普通对话。
- `final`：结束执行并输出最终答案。

具体可用行动取决于当前节点和路由配置。

### 核心流程

```text
用户问题
   ↓
Memory Extractor
   ↓
Brain 决策
   ↓
选择 Action
   ↓
Executor 执行
   ↓
Observation 执行结果
   ↓
Brain 再次决策
   ↓
继续执行或输出最终答案
```

### 核心理解

Agent 不只是接收问题并生成回答，而是可以根据目标选择行动、获取执行结果，并据此决定下一步操作。

---

## 10. Phase 7：LangGraph Agent 流程控制 ✅

### 学习内容

- State。
- Node。
- Edge。
- Conditional Edge。
- StateGraph。
- START 与 END。
- Checkpoint。
- 状态路由和节点协作。

### State

使用 `TypedDict` 管理 Agent 状态，包括：

- `question`
- `thought`
- `action`
- `observation`
- `answer`
- `step`
- `source`
- `long_memory`
- `new_memory`
- `memory_saved`
- `has_error`
- `error`
- `retry_count`
- `tool_history`
- `plan`
- `current_plan_step`
- `current_task`

具体字段以项目当前 `agent/state.py` 为准。

### Node

主要节点包括：

- `memory_extractor_node`
- `memory_save_node`
- `brain_node`
- `executor_node`
- `planner_node`
- `plan_progress_node`
- `plan_step_judge_node`
- `error_handler_node`

### Router

- Memory Router：判断是否需要保存新记忆。
- Agent Router：根据当前行动决定下一步执行节点。
- 计划推进路由：根据任务执行状态判断是否进入下一步。
- 错误处理路由：配合异常状态和重试逻辑。

### Checkpoint

使用 `MemorySaver` 保存图执行过程中的状态，并支持基于 Thread 的状态管理和流程恢复。

需要注意，内存型 Checkpoint 不等同于跨进程的永久持久化存储。

### 核心理解

LangGraph 将 Agent 的执行过程组织成状态图，通过节点和路由管理复杂任务的执行流程。

---

## 11. Phase 8：MCP 工具集成 ✅

### 学习内容

- Model Context Protocol。
- MCP Server 与 MCP Client。
- 工具发现与工具调用。
- Tool Schema 与参数传递。
- Resource 相关机制。
- 将知识库能力接入 MCP。

### 项目结构

```text
mcp_demo/
├── mcp_agent_demo.py
└── mcp_server.py（以当前仓库实际文件为准）
```

### 已接入工具

- `add`：加法计算。
- `get_weather`：天气查询演示工具。
- `search_notes`：笔记检索。
- `search_knowledge_base`：RAG 知识库检索。

工具的具体数据来源和可用性以当前 Server 实现为准；演示工具不应被当作真实实时服务的保证。

### 工具发现与调用流程

```text
MCP Client
    ↓
list_tools()
    ↓
获取工具名称、描述和参数结构
    ↓
将可用工具信息提供给 LLM
    ↓
LLM 选择工具并生成参数
    ↓
MCP Client 发起调用
    ↓
MCP Server 执行工具
    ↓
返回工具结果
```

### 已验证内容

- MCP Server 启动与 Client 连接。
- 工具发现。
- 加法工具调用。
- 天气演示工具调用。
- RAG 知识库检索工具调用。
- 通过 Agent 流程使用 MCP 工具。

### 核心理解

MCP 提供标准化的上下文和工具交互方式，使应用可以通过统一协议发现与调用外部能力。

---

## 12. Phase 9：Planner 多步骤任务规划 ✅

### 学习内容

- 将复杂任务拆分为多个子任务。
- 根据当前计划执行任务。
- 保存当前计划步骤与执行状态。
- 根据执行结果推进计划。

### 已实现能力

- `planner_node`：生成任务计划。
- `plan_progress_node`：推进计划步骤。
- `plan_step_judge_node`：判断步骤完成情况。
- 将 `current_task` 传递给执行逻辑。
- 将当前任务用于指导 RAG 检索等操作。
- 结合 Agent 状态控制多步骤执行。

### 已完成的端到端测试

测试问题：

> 请先查询知识库中关于 RAG 的资料，再根据查询结果总结 RAG 的工作原理。

Planner 将任务拆分为多个步骤，Agent 逐步执行任务，并在计划步骤完成后推进到后续步骤，最终输出 RAG 工作原理的总结。

### 核心理解

Planner 负责把目标拆分为可执行任务，Agent 负责执行任务、观察结果并推进整体流程。

跑通多步骤规划不代表计划质量、任务完成判定和所有异常场景都已经达到成熟水平。

---

## 13. Phase 10：Agent 工程化优化 🔄

### 已实现能力

- 最大执行循环次数控制。
- 工具调用历史 `tool_history`。
- 错误状态记录。
- 重试次数控制。
- 错误处理节点。
- Planner 与 Agent 执行流程结合。
- 计划步骤推进。
- 工具执行结果传递。
- 统一 RAG 服务调用。
- RAG 检索结果结构化。
- Reranker 检索结果重排。

### 工程化完善成果

近期完成了以下工作：

- 整理单元测试和集成测试结构。
- 补齐项目依赖清单。
- 验证主要模块的异常处理逻辑。
- 验证 Planner 多步骤执行相关逻辑。
- 完成 Reranker 功能测试。
- 完成 Docker 环境下的核心功能回归验证。

### 自动化测试

测试目录：

```text
tests/
├── unit/
│   ├── test_error_recovery.py
│   ├── test_fastapi_errors.py
│   ├── test_llm.py
│   ├── test_memory_save_recovery.py
│   ├── test_planner.py
│   ├── test_planner_flow.py
│   └── test_planner_graph.py
└── integration/
    └── test_mcp.py
```

执行测试：

```bash
pytest -q
```

近期测试结果：

```text
45 passed
```

测试覆盖 LLM、Planner、错误恢复、FastAPI 错误处理、记忆保存恢复和 MCP 集成等内容。

### 依赖管理

项目使用：

- `requirements.txt`：运行依赖。
- `requirements-dev.txt`：开发和测试依赖。

开发依赖通过以下方式安装：

```bash
pip install -r requirements-dev.txt
```

### 后续优化方向

- 统一异常类型与错误信息。
- 完善工具失败后的恢复策略。
- 验证重试次数和终止条件的边界情况。
- 避免工具被无意义地重复调用。
- 规范日志输出与调试开关。
- 增加更多自动化测试。
- 改善检索相关性及计划步骤完成判定。
- 统一 API 错误响应格式。

---

## 14. Phase 11：FastAPI 服务化 ✅

### 学习内容

- 使用 FastAPI 构建 HTTP API。
- 使用 Uvicorn 运行 ASGI 服务。
- 接收 JSON 请求。
- 将 Agent 能力封装为服务接口。
- 通过 Swagger UI 测试接口。

### 主要文件

```text
fastapi_app.py
```

### 已验证接口

**健康检查**

```http
GET /
```

**Agent 问答**

```http
POST /chat
Content-Type: application/json
```

请求示例：

```json
{
  "question": "请查询知识库，告诉我 RAG 是什么。"
}
```

此外还提供会话管理相关接口：

- `GET /sessions`
- `POST /sessions`
- `GET /sessions/{session_id}/messages`
- `DELETE /sessions/{session_id}`
- `POST /sessions/{session_id}/chat`

具体请求和响应结构以 FastAPI OpenAPI 文档为准。

### 接口文档

服务启动后访问：

```text
http://localhost:8000/docs
```

OpenAPI JSON：

```text
http://localhost:8000/openapi.json
```

### 后续优化方向

- 请求与响应模型规范化。
- 统一异常处理。
- 日志与请求追踪。
- 超时和并发控制。
- 用户会话隔离。
- API 认证与访问控制。

---

## 15. Phase 12：Docker 容器化部署与验证 ✅

### 学习内容

- Docker 镜像构建。
- Dockerfile 编写。
- `.dockerignore` 配置。
- 环境变量注入。
- 数据卷挂载。
- 容器运行与日志排查。
- NVIDIA Container Toolkit。
- Docker GPU 推理。

### Docker 相关文件

```text
ai-study-agent/
├── .dockerignore
├── docker-compose.yml
└── docker/
    └── Dockerfile
```

实际使用的 Dockerfile 位于 `docker/Dockerfile`。

### Docker 镜像构建

当前 Dockerfile 使用：

- `python:3.12-slim`。
- GPU 版 PyTorch 2.7.1+cu128。
- 项目运行依赖。
- Agent、RAG、MCP、Tools 和 FastAPI 相关代码。

构建命令：

```bash
docker build -f docker/Dockerfile -t ai-study-agent:test .
```

### GPU 环境验证

本机使用 WSL2，安装并配置 NVIDIA Container Toolkit，使 Docker 容器能够访问 NVIDIA GPU。

容器内验证结果：

```text
PyTorch: 2.7.1+cu128
CUDA available: True
GPU: NVIDIA GeForce RTX 2060
```

Reranker 模型也已在容器内成功加载，并完成 GPU 推理。

### 启动测试容器

本次实际使用独立测试容器，避免影响原有容器和数据：

```bash
docker run -d \
  --name ai-study-agent-test \
  --gpus all \
  --env-file .env \
  -p 8001:8000 \
  -v ${RERANKER_MODEL_PATH:-./models/bge-reranker-base}:/models/bge-reranker-base:ro \
  -v ai-study-agent-test-chroma:/app/chroma_db \
  -v ai-study-agent-test-storage:/app/storage \
  ai-study-agent:test
```

说明：

- 宿主机 `8001` 映射到容器 `8000`。
- `--gpus all` 允许容器访问 GPU。
- Reranker 模型通过只读挂载提供。可通过 RERANKER_MODEL_PATH 指定宿主机模型目录，默认使用 ./models/bge-reranker-base。
- ChromaDB 和 storage 使用独立 Docker 命名卷。
- 测试数据与宿主机原始知识库隔离。

上述模型路径是本次测试环境中的实际路径，其他机器部署时需要根据模型存放位置调整。

### 容器状态与日志

查看容器：

```bash
docker ps
```

查看日志：

```bash
docker logs --tail 100 ai-study-agent-test
```

持续查看：

```bash
docker logs -f ai-study-agent-test
```

### API 验证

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

### 已完成的部署验证

| 验证项目            | 结果 |
| --------------- | -- |
| Docker 镜像构建     | ✅  |
| 容器启动            | ✅  |
| GPU 设备访问        | ✅  |
| GPU 版 PyTorch   | ✅  |
| Reranker 模型加载   | ✅  |
| Reranker GPU 推理 | ✅  |
| FastAPI 服务运行    | ✅  |
| 健康检查接口          | ✅  |
| API 路由文档        | ✅  |
| 会话创建与问答         | ✅  |
| Ollama API 连接   | ✅  |
| ChromaDB 数据卷挂载  | ✅  |
| 测试知识库数据复制       | ✅  |
| 容器重启后读取 RAG 数据  | ✅  |
| Planner 任务规划    | ✅  |
| Agent 执行 RAG 检索 | ✅  |
| Reranker 重排结果   | ✅  |
| LLM 生成最终回答      | ✅  |

### Docker 中的完整执行链路

```text
用户 / 浏览器
      ↓
Docker 容器中的 FastAPI
      ↓
LangGraph Agent
      ↓
Planner 任务规划
      ↓
Brain 决策
      ↓
Executor 执行
      ↓
RAG 统一检索服务
      ↓
ChromaDB 向量召回
      ↓
GPU Reranker 精排
      ↓
Ollama API
      ↓
本地大语言模型
      ↓
返回最终回答
```

本次通过容器日志确认了 Planner、Executor、RAG 检索服务、ChromaDB 和 Reranker 的完整执行过程。

### 数据持久化说明

- ChromaDB 测试数据使用 Docker 命名卷保存。
- 本次已将宿主机原有知识库数据复制到独立测试卷。
- 容器重启后已验证能够继续读取知识库数据。
- 会话数据当前采用内存管理，容器重启后会话需要重新创建。
- 不应将内存型会话或 Checkpoint 描述为永久持久化存储。

### Docker Compose 说明

项目保留了 `docker-compose.yml`，但当前配置仍指向 `ai-study-agent:latest`，且尚未同步本次 GPU、Reranker 模型挂载和测试数据卷配置。

因此，本次 Docker 验证以实际执行成功的 `docker build` 和 `docker run` 为准。Compose 配置的同步与独立验证仍属于后续完善事项。

### 部署环境说明

本次验证环境：

- WSL2 Ubuntu。
- Docker Engine。
- NVIDIA Container Toolkit。
- NVIDIA GeForce RTX 2060。
- GPU 版 PyTorch。
- 本地 Ollama 服务。

本次完成的是容器化运行和核心功能验证，并不代表项目已经达到生产环境部署标准。

---

## 16. 项目目录结构

项目主要目录和文件如下：

```text
ai-study-agent/
├── agent/
│   ├── __init__.py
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
│   ├── __init__.py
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
│   └── __init__.py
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
- `storage/`：记忆相关存储模块；个人记忆数据不纳入 Git。
- `frontend/`：Vue 前端应用。
- `docker/`：Docker 镜像构建配置。
- `database.py`：SQLite 数据库及会话持久化相关逻辑。
- `fastapi_app.py`：FastAPI HTTP 服务入口。
- `main.py`：命令行运行入口。
- `config.py`：应用环境配置。
- `.env.example`：环境变量配置模板，不包含真实密钥。

### 本地运行数据说明

以下目录和文件属于本地运行数据，默认不纳入 Git：

- `data/`：本地学习资料。
- `chroma_db/`：ChromaDB 向量数据库运行时数据。
- `instance/`：本地数据库等运行时文件。
- `storage/user_memory.json`：本地个人记忆数据。
- `frontend/node_modules/` 和 `frontend/dist/`：前端依赖及构建产物。

---


---

## 17. 本地运行与环境配置

### 17.1 环境要求

- Python 3.12。
- Ollama。
- 已下载并配置需要使用的模型。
- 项目运行依赖。

使用 GPU 进行 Reranker 推理时，还需要配置对应的 PyTorch CUDA 环境。

### 17.2 配置环境变量

参考 `.env.example` 创建本地 `.env` 文件。

示例：

```env
OLLAMA_BASE_URL=http://YOUR_OLLAMA_HOST:11434
OLLAMA_MODEL=qwen2:7b-instruct-q4_K_S
```

请将示例地址替换为实际可访问的 Ollama 地址。

Docker 容器内使用的 Ollama 地址必须能够从容器网络访问，不能直接假设容器内的 `localhost` 就是宿主机。

### 17.3 安装依赖

运行环境：

```bash
pip install -r requirements.txt
```

开发与测试环境：

```bash
pip install -r requirements-dev.txt
```

### 17.4 启动 API

```bash
uvicorn fastapi_app:app --host 0.0.0.0 --port 8000
```

访问：

```text
http://localhost:8000/docs
```

### 17.5 运行自动化测试

```bash
pytest -q
```

---

## 18. 当前能力总结

- [✔] Ollama 本地大模型调用
- [✔] 多轮对话
- [✔] 长期用户记忆
- [✔] System Prompt 控制
- [✔] 基础 Tool Calling
- [✔] PDF 知识库 RAG
- [✔] ChromaDB 持久化
- [✔] PDF 增量更新
- [✔] 结构化检索结果
- [✔] RAG 统一检索服务
- [✔] BGE Reranker 相关性重排
- [✔] Agent 自主决策
- [✔] LangGraph 状态图
- [✔] Checkpoint 状态管理
- [✔] MCP 工具发现与调用
- [✔] RAG 检索工具接入 MCP
- [✔] Planner 多步骤任务规划
- [✔] 错误恢复相关机制
- [✔] FastAPI HTTP 服务
- [✔] 自动化测试结构
- [✔] 45 项自动化测试通过
- [✔] Docker 镜像构建
- [✔] Docker GPU 环境验证
- [✔] 容器内 Reranker 推理
- [✔] Docker 容器运行
- [✔] 容器内 RAG 完整链路验证
- [✔] 容器重启后的知识库数据读取验证

---

## 19. 后续开发计划

### 第一阶段：工程质量完善

- [ ] 继续完善异常处理和恢复策略。
- [ ] 验证最大循环次数与重试边界。
- [ ] 改进 Planner 的任务分解和完成判定。
- [ ] 优化 RAG 检索质量。
- [ ] 增加更多自动化测试。
- [ ] 完善日志和配置管理。

### 第二阶段：部署完善

- [ ] 同步更新 Docker Compose 配置。
- [ ] 验证 Docker Compose GPU 部署。
- [ ] 验证删除并重新创建容器后的数据持久性。
- [ ] 完善环境变量模板。
- [ ] 增加部署故障排查指南。
- [ ] 验证全新环境部署流程。

### 第三阶段：前端开发

- [ ] 开发前端交互界面。
- [ ] 完善会话管理。
- [ ] 优化 API 返回结构。
- [ ] 增加用户访问控制。
- [ ] 改善运行状态与错误提示。

### 第四阶段：GitHub 与求职准备

- [ ] 整理 GitHub 仓库。
- [ ] 补充架构图与核心流程图。
- [ ] 编写项目演示说明。
- [ ] 整理技术难点和解决方案。
- [ ] 准备简历项目描述和面试讲解材料。

---

## 20. 最终目标

将 AI Study Agent 打造成一个具备完整工程结构的个人 AI 应用项目，能够展示：

- LLM 应用开发能力。
- RAG 知识库构建与检索优化能力。
- Agent 架构设计能力。
- LangGraph 流程编排能力。
- MCP 工具集成能力。
- FastAPI 服务化能力。
- Docker 容器化部署能力。
- GPU 推理环境配置能力。
- 自动化测试、调试与工程化优化能力。

项目最终目标是形成一个可运行、可展示、可复现、可持续扩展的 AI 应用开发作品，为 GitHub 展示、简历项目经历和 AI 应用开发岗位面试提供支撑。
