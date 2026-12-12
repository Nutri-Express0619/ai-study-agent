# AI Study Agent 系统架构图

## 整体系统架构

~~~mermaid
flowchart TB
    subgraph Frontend["前端交互层"]
        UI["Vue 3 前端"]
        API["Axios API 请求"]
        SSE["SSE 流式通信"]
        UI --> API
        UI --> SSE
    end

    subgraph Backend["后端服务层"]
        FASTAPI["FastAPI"]
        SESSION["会话管理"]
        STREAM["流式响应管理"]
        SQLITE[("SQLite 会话数据库")]
        API --> FASTAPI
        SSE --> FASTAPI
        FASTAPI --> SESSION
        FASTAPI --> STREAM
        SESSION --> SQLITE
    end

    subgraph Agent["Agent 核心层 · LangGraph"]

        START_NODE(["START"])

        EXTRACTOR["Memory Extractor<br/>记忆提取"]
        SAVE["Memory Save<br/>记忆保存"]
        PLANNER["Planner<br/>任务规划"]
        BRAIN["Brain<br/>意图判断与任务路由"]
        EXECUTOR["Executor<br/>任务执行"]
        JUDGE["Plan Step Judge<br/>计划步骤验收"]
        PROGRESS["Plan Progress<br/>计划推进"]
        SUMMARY["Final Summary<br/>最终答案生成"]
        ERROR["Error Handler<br/>错误处理与恢复"]

        END_NODE(["END"])

        START_NODE --> EXTRACTOR

        EXTRACTOR -->|"需要保存记忆"| SAVE
        EXTRACTOR -->|"无需保存记忆"| PLANNER
        SAVE --> PLANNER

        PLANNER --> BRAIN
        BRAIN -->|"继续执行"| EXECUTOR
        BRAIN -->|"需要总结"| SUMMARY
        BRAIN -->|"结束"| END_NODE

        EXECUTOR -->|"计划任务执行完成（含联网搜索）"| JUDGE
        EXECUTOR -->|"普通任务执行完成"| BRAIN
        EXECUTOR -->|"非计划任务联网搜索完成"| SUMMARY

        JUDGE -->|"步骤完成"| PROGRESS
        JUDGE -->|"需要继续"| BRAIN
        JUDGE -->|"计划失败"| END_NODE

        PROGRESS -->|"还有后续任务"| BRAIN
        PROGRESS -->|"计划完成"| SUMMARY

        SUMMARY --> END_NODE

        EXTRACTOR -.->|"异常"| ERROR
        SAVE -.->|"异常"| ERROR
        PLANNER -.->|"异常"| ERROR
        BRAIN -.->|"异常"| ERROR
        EXECUTOR -.->|"异常"| ERROR
        JUDGE -.->|"异常"| ERROR
        PROGRESS -.->|"异常"| ERROR
        SUMMARY -.->|"异常"| ERROR

        ERROR --> ER{"Error Recovery Router"}

        ER -->|"第二次 search_web 失败"| SUMMARY
        ER -->|"Brain / Executor 重试耗尽"| SUMMARY
        ER -->|"其他错误重试耗尽"| END_NODE
        ER -->|"允许重试"| REC["根据 error_stage 路由"]

        REC -->|"memory_extractor"| EXTRACTOR
        REC -->|"memory_save"| SAVE
        REC -->|"planner"| PLANNER
        REC -->|"brain"| BRAIN
        REC -->|"executor"| BRAIN
        REC -->|"plan_step_judge"| JUDGE
        REC -->|"final_summary / validation"| SUMMARY
    end

    subgraph Tools["模型与工具层"]
        LLM["Ollama 本地大模型"]
        RAG["RAG 知识检索"]
        RERANKER["BGE Reranker"]
        CHROMA[("ChromaDB 向量数据库")]
        MCP["MCP 工具服务"]
        EMBEDDING["nomic-embed-text"]

        RAG --> EMBEDDING
        RAG --> CHROMA
        RAG --> RERANKER
    end

    subgraph Storage["记忆与状态存储层"]
        MEMORY_JSON[("JSON 长期记忆")]
        CHECKPOINT["LangGraph MemorySaver<br/>内存型 Checkpointer"]
    end

    FASTAPI --> START_NODE

    EXECUTOR --> LLM
    EXECUTOR --> RAG
    EXECUTOR --> MCP

    EXTRACTOR --> MEMORY_JSON
    SAVE --> MEMORY_JSON
    Agent -.-> CHECKPOINT
~~~

## 核心模块说明

| 模块 | 主要职责 |
|---|---|
| Vue 3 前端 | 对话交互、会话管理、消息展示 |
| FastAPI | 提供后端 API、管理会话与流式响应 |
| Memory Extractor | 从对话中提取值得保存的信息 |
| Memory Save | 将提取的长期记忆持久化 |
| Planner | 将复杂任务拆解为多个执行步骤 |
| Brain | 判断当前任务类型并决定执行路径 |
| Executor | 调用模型、RAG 或 MCP 工具完成任务 |
| Plan Step Judge | 验收当前计划步骤是否完成 |
| Plan Progress | 推进计划并判断是否完成 |
| Final Summary | 整理执行结果并生成最终回答 |
| Error Handler | 处理异常、执行重试和恢复 |
| MemorySaver | 使用内存型 Checkpointer 保存 LangGraph 工作流检查点，不等同于长期持久化存储 |
| SQLite | 持久化会话数据 |
| ChromaDB | 存储和检索向量知识 |
| JSON Memory | 保存用户长期记忆 |

## 技术架构特点

- **工作流编排：** 使用 LangGraph 管理 Agent 节点、条件路由和执行状态。
- **任务规划：** Planner 将复杂请求拆解为多个步骤，并通过步骤验收机制控制执行过程。
- **知识检索：** 使用 ChromaDB、Embedding 和 BGE Reranker 实现 RAG 检索增强。
- **长期记忆：** 通过记忆提取、记忆保存和 JSON 文件实现跨会话记忆。
- **工具扩展：** 通过 MCP 接入外部工具能力。
- **错误恢复：** 通过 Error Handler 和重试路由处理执行异常。
- **状态管理：** 使用 LangGraph MemorySaver 保存工作流检查点。
- **前后端通信：** 使用 FastAPI 提供接口，通过 SSE 实现流式输出。
