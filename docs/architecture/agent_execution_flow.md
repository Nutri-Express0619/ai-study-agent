# Agent 核心执行流程

本文档基于项目当前版本的核心代码，说明 AI Study Agent 从接收用户问题到完成任务的执行过程，包括 LangGraph 工作流、Planner 任务规划、Brain 决策、Executor 执行、步骤验收、长期记忆以及异常恢复机制。

## 1. 核心执行流程

AI Study Agent 使用 LangGraph 构建有状态的 Agent 工作流。

用户请求进入后，首先经过 Memory Extractor，判断用户是否明确提出长期记忆操作；随后进入 Planner 生成任务计划，再由 Brain 和 Executor 配合执行任务。

对于存在执行计划的任务，每个步骤执行后都需要经过 Plan Step Judge 验收。只有通过验收，才能推进到下一个计划步骤。

```mermaid

flowchart TB
    START([START]) --> ME[Memory Extractor]

    ME -->|发生错误| EH[Error Handler]
    ME -->|存在新记忆| MS[Memory Save]
    ME -->|没有新记忆| PL[Planner]

    MS -->|发生错误| EH
    MS -->|保存流程结束| PL

    PL -->|发生错误| EH
    PL -->|计划失败或计划无效| END1([END])
    PL -->|计划有效| BR[Brain]

    BR -->|发生错误| EH
    BR -->|正常决策| BCR{Brain Router}

    BCR -->|continue| EX[Executor]
    BCR -->|summary| FS[Final Summary]
    BCR -->|end| END2([END])

    EX -->|发生错误| EH
    EX -->|正常执行| EXR{Executor Router}

    EXR -->|存在活动计划| SJ[Plan Step Judge]
    EXR -->|无计划且 action 为 search_web| FS
    EXR -->|无计划且为其他行动| BR

    SJ -->|发生错误| EH
    SJ -->|plan_failed| END3([END])
    SJ -->|步骤验收通过| PP[Plan Progress]
    SJ -->|步骤验收未通过| BR

    PP -->|发生错误| EH
    PP -->|还有剩余步骤| BR
    PP -->|计划全部完成| FS

    FS -->|最终总结校验失败| EH
    FS -->|成功或其他结束情况| END4([END])

    EH --> ERRR{Error Recovery Router}

    ERRR -->|第二次 search_web 执行失败| FS
    ERRR -->|全局重试耗尽：Brain 或 Executor| FS
    ERRR -->|全局重试耗尽：其他阶段或未知阶段| END5([END])

    ERRR -->|重试仍允许| MAP{根据 error_stage 恢复}

    MAP -->|memory_extractor| ME
    MAP -->|memory_save| MS
    MAP -->|planner| PL
    MAP -->|brain| BR
    MAP -->|executor| BR
    MAP -->|plan_step_judge| SJ
    MAP -->|final_summary 或 final_summary_validation| FS
    MAP -->|其他或未知阶段| END6([END])

```

说明：

- 图中展示的是主要执行路径，具体分支由 `graph.py` 中的条件路由函数决定。
- Error Handler 根据错误阶段和恢复条件选择后续节点。
- Executor 执行失败后，恢复流程回到 Brain 重新决策，而不是简单地重复执行原动作。
- `MemorySaver` 不属于上述业务节点，具体作用见第 7 节。

## 2. Memory：长期记忆处理

### 2.1 Memory Extractor

Memory Extractor 是每轮工作流的入口节点。

它首先判断用户是否明确提出记忆操作，例如：

- 新增一条长期记忆。
- 修改已经保存的记忆。
- 删除指定的记忆。

如果未识别到明确的记忆操作，则不生成 new_memory，后续直接进入 Planner，不执行 Memory Save。

如果识别到有效的记忆操作，则生成 `new_memory`，交给后续节点保存。

### 2.2 Memory Router

Memory Router 根据 `new_memory` 判断是否需要进入记忆保存流程：

- 存在新记忆：进入 Memory Save。
- 不存在新记忆：进入 Planner。

### 2.3 Memory Save

Memory Save 负责执行具体的长期记忆操作：

- `add`：新增记忆。
- `update`：更新记忆。
- `delete`：删除记忆。

操作完成后重新读取长期记忆，并更新工作流状态。

长期记忆的实际读写由项目的 Memory 模块负责。

## 3. Planner：任务规划

Planner 负责理解用户的整体目标，并将复杂任务拆解为多个有序步骤。

### 3.1 任务规划

Planner 根据用户问题生成执行计划。

对于简单任务，可以使用确定性的简单任务识别逻辑，直接生成单步骤计划；对于复杂任务，则调用 LLM 生成结构化计划。

计划经过 JSON 解析和结构校验后，形成包含任务步骤的 `plan`。

### 3.2 计划初始化

Planner 节点完成计划生成后，初始化以下状态：

- `plan`：完整任务计划。
- `current_plan_step`：当前计划步骤编号。
- `current_task`：当前步骤的具体任务。
- `plan_results`：已经通过验收的步骤结果。
- `evidence_results`：执行过程中获取的候选证据。

如果计划生成失败，或计划中不存在有效的第一步任务，则设置 `plan_failed=True`，并结束当前工作流。

需要区分的是：

- **计划生成失败：** 属于业务层面的计划失败，通过 `plan_failed` 标记结束流程。
- **LLM 请求异常：** 属于系统执行异常，通过错误状态交给 Error Handler 处理。

### 3.3 Planner 与 Brain 的协作

Planner 负责决定任务应该如何拆解，但不负责具体执行。

Brain 根据当前步骤决定下一步行动，Executor 负责执行行动。

因此，Planner、Brain 和 Executor 分别承担：

| 模块 | 职责 |
|---|---|
| Planner | 拆解整体任务 |
| Brain | 决定当前步骤如何执行 |
| Executor | 执行具体行动 |

## 4. Brain：决策中心

Brain 是 Agent 的决策中心。

它根据用户问题、当前计划、对话历史、长期记忆、工具调用历史和已有证据，判断下一步应该采取什么行动。

### 执行步数与计划保护机制

Brain Router 通过 `MAX_STEP = 15` 限制工作流执行步数。当 `step > 15` 时：

- 普通任务进入 Final Summary，生成当前阶段的总结。
- 正在执行的 Planner 任务直接结束，避免计划尚未完成却被当作成功。

对于正在执行的 Planner 任务，Brain 不允许通过 `final` Action 提前进入最终总结。只有 `plan_completed=True` 时，才允许进入 Final Summary。

全局错误重试由 `MAX_RETRY = 1` 控制。`can_retry()` 在 `retry_count <= 1` 时返回允许重试，超过该阈值后不再允许重试。

### Brain 决策上下文与可靠性保护

Brain 在决策时综合使用以下上下文：

- 用户当前问题与最近 10 条有效历史对话。
- 用户长期记忆。
- Planner 生成的完整计划与当前步骤。
- 当前步骤的验收重试次数及上一次验收反馈。
- 此前成功获取的执行证据。
- 当前观察结果、工具调用历史及全局错误状态。

Brain 会先执行确定性规则判断，例如识别用户明确指定的本地工具或 MCP 工具，以及判断已有工具结果是否足以结束普通任务，再根据上下文调用 LLM 生成决策。

**决策可靠性保护：**

1. 通过 `allowed_actions` 限定六种合法行动类型。
2. 通过 `parse_action()` 解析 JSON，并校验结果类型及 Action 合法性。
3. 首次决策输出不合法时，追加纠错提示并重新请求一次。
4. 连续两次无法生成合法决策 JSON 时，设置 `_decision_failed=True`，由 Brain 节点转换为错误状态，交给 Error Handler 处理。
5. 活动计划尚未完成时，如果 LLM 选择 `final`，Brain 会将其转换为 `chat`，防止提前结束计划。

Brain 只负责理解上下文和选择下一步行动，不直接执行工具，也不负责全局错误重试及最终计划步骤验收。

### 4.1 六种行动类型

Brain 当前支持六种行动：

| Action | 功能 |
|---|---|
| `mcp` | 调用 MCP 工具 |
| `rag` | 检索本地知识库 |
| `tool` | 调用本地工具 |
| `memory` | 查询长期记忆 |
| `chat` | 普通对话或当前步骤内容生成 |
| `final` | 结束当前任务并进入相应结束流程 |

Brain 只负责生成决策，不直接执行工具。

### 4.2 决策上下文

Brain 会综合考虑：

- 用户原始问题。
- 当前 Planner 计划和步骤任务。
- 最近的对话历史。
- 用户长期记忆。
- 之前的工具调用记录。
- 已获取的执行证据。
- 上一次步骤验收失败的反馈。
- 当前错误恢复状态。

这些信息帮助 Brain 在多步骤任务中保持执行方向的一致性。

### 4.3 Planner 保护机制

当 Planner 计划仍在执行时，Brain 不能随意提前结束整个任务。

项目通过 `guard_planner_action` 对决策进行约束，避免当前计划尚未完成时直接选择 `final`。

### 4.4 Brain 路由

Brain 决策完成后，由 `should_continue` 判断下一步：

- `continue`：进入 Executor。
- `summary`：进入 Final Summary。
- `end`：结束工作流。

此外，还会检查计划是否失败、是否完成、全局错误重试次数以及 Graph 执行步数。

## 5. Executor：任务执行中心

Executor 根据 Brain 生成的 Action 执行具体任务。

### 5.1 RAG

当 Action 为 `rag` 时：

1. 根据当前任务或用户问题构造检索请求。
2. 调用知识检索模块。
3. 获取相关知识库内容。
4. 将检索结果组织为上下文。
5. 调用 LLM 生成回答。

检索结果会被保存到执行状态中，供后续步骤和验收使用。

### 5.2 Memory

当 Action 为 `memory` 时：

1. 读取用户长期记忆。
2. 将记忆内容提供给 LLM。
3. 根据长期记忆回答用户问题。

### 5.3 MCP

当 Action 为 `mcp` 时，Executor 通过 MCP Client 调用对应工具。

当前涉及的工具包括：

- `search_knowledge_base`
- `search_web`
- `get_weather`
- `add`

其中，联网搜索具有独立的次数统计和原始证据保存机制。

搜索结果会被整理为上下文，交给 LLM 生成回答。

### 5.4 本地工具

当 Action 为 `tool` 时，Executor 从本地 `tool_registry` 中查找对应工具，并执行相应函数。

### 5.5 Chat

当 Action 为 `chat` 时，Executor 根据当前任务、对话历史和已有上下文生成回答。

如果当前步骤此前验收失败，会结合 `plan_step_feedback` 重新组织执行内容，避免直接复用未通过验收的结果。

## 6. Plan Step Judge：计划步骤验收

Plan Step Judge 是 Planner 多步骤执行中的重要环节。

**Executor 执行成功，不代表当前计划步骤已经完成。**

因此，项目增加了独立的步骤验收机制。

### 6.1 候选证据

Executor 执行成功并获得有效结果后，由 Executor 节点将结果保存到 evidence_results，作为后续步骤验收的候选证据。

每条候选证据包含：

- `step`：所属计划步骤。
- `task`：对应任务。
- `source`：结果来源。
- `observation`：执行观察结果。
- `answer`：候选回答。
- `accepted`：是否通过验收。

刚保存的候选证据默认 `accepted=False`。

### 6.2 步骤验收

Plan Step Judge 根据当前步骤、执行结果和用户原始问题判断当前任务是否真正完成。

对于普通步骤，会调用 `judge_plan_step`，由 LLM 判断结果是否满足当前任务要求。

对于符合特定条件的联网搜索步骤，则可以通过确定性规则检查有效且不重复的网页来源数量，满足要求后直接通过验收。

### 6.3 验收通过

验收通过后：

1. 将当前步骤结果加入 `plan_results`。
2. 将对应候选证据标记为 `accepted=True`。
3. 进入 Plan Progress，推进计划。

### 6.4 验收失败

验收失败后：

1. 记录失败反馈。
2. 清除当前步骤未通过的执行结果。
3. 增加 `plan_step_retry_count`。
4. 返回 Brain，重新决定当前步骤的执行方式。

当前步骤最多允许两次重新尝试；超过限制后，将计划标记为失败。

## 7. Plan Progress：计划推进

Plan Progress 负责根据当前步骤的验收结果推进任务。

只有 `plan_step_completed=True` 时，才允许推进。

如果还有剩余步骤：

- 更新 `current_plan_step`。
- 更新 `current_task`。
- 重置步骤验收状态和步骤级重试次数。
- 返回 Brain，执行下一步。

如果所有步骤均已完成：

- 设置 `plan_completed=True`。
- 清空 `current_task`。
- 进入 Final Summary。

这样可以保证多步骤任务按照计划顺序执行，而不是在某一步尚未完成时直接跳到下一步。

## 8. Final Summary：最终答案生成

Final Summary 负责将已经完成的计划步骤整理为最终回答。

### 8.1 汇总依据

当存在 `plan_results` 时，优先使用已经通过步骤验收的结果。

最终总结不会将尚未通过验收的候选证据直接视为已完成的计划结果。

### 8.2 输出生成

Final Summary 根据用户原始问题、计划执行结果和输出要求生成最终答案。

### 8.3 输出校验

项目会对生成结果进行校验，包括用户要求的格式和内容约束。

如果输出不符合要求，会尝试修正答案。

如果最终校验仍然失败，则设置错误状态，交由 Error Handler 处理。

## 9. Error Handler：异常处理与恢复

Error Handler 负责处理工作流中的异常。

项目通过 `has_error`、`error`、`error_stage`、`error_type` 和 `retry_count` 等字段记录异常状态。

### 9.1 异常来源

异常可能发生在：
- Memory Extractor。
- Memory Save。
- Planner。
- Brain。
- Executor。
- Plan Step Judge。
- Plan Progress。
- Final Summary。
其中，Final Summary 的输出校验异常也会进入错误恢复流程。

### 9.2 错误状态整理

Error Handler 会：

1. 读取错误原因和发生阶段。
2. 记录错误类型和当前重试次数。
3. 清除当前错误标记。
4. 清除当前执行观察结果和答案。
5. 将异常信息写入 `thought`，供后续决策参考。

Error Handler 不直接重新执行原操作，而是将错误上下文交给后续恢复节点。

### 9.3 恢复策略

恢复节点由 LangGraph 的条件路由决定。

在全局重试仍然允许时，根据 error_stage 选择恢复节点：

memory_extractor：重新进入 Memory Extractor。

memory_save：重新进入 Memory Save。

planner：重新进入 Planner。

brain：重新进入 Brain。

executor：返回 Brain，重新决策。

plan_step_judge：重新进入 Plan Step Judge。

final_summary 或 final_summary_validation：重新进入 Final Summary。

特殊情况：

第二次 search_web 执行失败：直接进入 Final Summary。

Brain 或 Executor 的全局重试耗尽：进入 Final Summary。

其他阶段或未知阶段的全局重试耗尽：结束工作流。

Error Handler 不会无条件重复执行失败节点，而是根据错误阶段、重试状态和特殊恢复规则决定后续流程。

### 9.4 多层重试控制

项目将不同类型的重试分开管理：

| 字段 | 控制对象 |
|---|---|
| `retry_count` | 全局错误重试 |
| `plan_step_retry_count` | 当前计划步骤验收重试 |
| `web_search_count` | 联网搜索次数 |

其中：

- 全局重试上限由 `router.py` 中的 `MAX_RETRY` 控制，当前值为 1。
- 步骤验收最多允许两次重新尝试。
- 联网搜索次数独立于全局错误重试次数。

## 10. AgentState：统一状态管理

项目通过 `AgentState` 定义 LangGraph 工作流共享的状态结构。

主要字段包括：

| 字段类别 | 代表字段 | 作用 |
|---|---|---|
| 用户输入 | `question` | 保存用户原始问题 |
| Brain 决策 | `thought`、`action` | 保存决策信息 |
| 执行结果 | `observation`、`answer`、`source` | 保存执行结果 |
| 错误状态 | `has_error`、`error`、`error_stage` | 保存异常信息 |
| 重试状态 | `retry_count`、`plan_step_retry_count` | 管理不同层级的重试 |
| 工具历史 | `tool_history` | 保存工具调用记录 |
| 对话历史 | `chat_history` | 保存上下文 |
| 长期记忆 | `long_memory`、`new_memory` | 管理记忆信息 |
| Planner | `plan`、`current_plan_step`、`current_task` | 管理计划执行 |
| 验收结果 | `plan_results`、`plan_step_completed` | 保存已验收结果 |
| 执行证据 | `evidence_results` | 保存候选执行证据 |
| 联网搜索 | `web_search_count`、`web_evidence` | 管理联网搜索 |

通过统一状态结构，各个节点能够共享执行上下文，并在节点切换时更新工作流状态。

## 11. LangGraph Checkpoint

项目使用 LangGraph 的 `MemorySaver` 作为 Checkpointer，并在编译工作流时传入：

```python
memory = MemorySaver()

app = workflow.compile(
    checkpointer=memory
)
```

Checkpoint 用于保存 LangGraph 工作流的状态检查点。

它与 AgentState 中的业务字段不同，也不是一个需要执行的业务节点。

需要注意，当前使用的 `MemorySaver` 是内存型 Checkpointer，主要用于保存运行期间的 LangGraph 工作流检查点，不等同于 SQLite、文件或数据库形式的长期持久化存储，也不能将其视为进程重启后仍然存在的持久化数据。

## 12. 核心设计总结

AI Study Agent 的核心执行机制可以概括为：

1. **Memory**：识别并处理用户明确提出的长期记忆操作。
2. **Planner**：将复杂任务拆解为有序步骤。
3. **Brain**：结合当前上下文决定下一步行动。
4. **Executor**：执行 RAG、MCP、本地工具、Memory 或 Chat 等操作。
5. **Plan Step Judge**：验收当前步骤是否真正完成。
6. **Plan Progress**：根据验收结果推进计划。
7. **Final Summary**：基于已完成的步骤生成最终答案。
8. **Error Handler**：处理异常并引导工作流恢复。

通过 LangGraph 将这些节点组织为有状态的工作流，项目实现了任务规划、动态决策、工具执行、结果验收、长期记忆和异常恢复的协同运行。