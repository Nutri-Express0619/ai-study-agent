import asyncio
from rag.service import retrieve_knowledge
from llm import call_llm, stream_llm
from tools.registry import tool_registry
from long_memory import get_user_memory
from agent.logger import log
from agent.mcp_client import MCPClient
import json
# =====================
# MCP Tool调用
# =====================
def call_mcp_tool(
        tool_name,
        args
):
    async def run():

        # 使用 async with 自动管理 MCP 连接
        async with MCPClient() as client:

            result = await client.call_tool(
                tool_name,
                args
            )

            output = []

            for item in result.content:

                if hasattr(item, "text"):

                    output.append(
                        item.text
                    )

            return "\n".join(output)

    return asyncio.run(
        run()
    )


def _build_tool_history_entry(
    tool_name,
    args,
    result=None,
    error=None,
    processing_error=None,
    answer_generation_error=None,
):
    """
    构建精简的 MCP 工具调用历史。

    原始工具结果仍由原有业务流程保存。
    这里仅记录供 Brain 判断后续行动使用的摘要。
    """

    entry = {
        "tool": tool_name,
        "args": args,
    }

    # MCP 调用本身失败
    if error is not None:
        entry["status"] = "error"
        entry["error"] = str(error)[:500]
        return entry

    # MCP 已经成功返回结果
    entry["status"] = "success"

    result_summary = ""

    # 联网搜索：只保留查询、数量和少量标题
    if tool_name == "search_web":
        try:
            data = json.loads(result)

            if isinstance(data, dict):
                results = data.get("results", [])

                if not isinstance(results, list):
                    results = []

                titles = [
                    item.get("title", "")
                    for item in results[:5]
                    if isinstance(item, dict)
                    and item.get("title")
                ]

                result_summary = (
                    f"搜索查询：{data.get('query') or args.get('query', '')}\n"
                    f"返回结果数量：{len(results)}\n"
                    f"部分标题：{'；'.join(titles) or '无'}"
                )

        except (json.JSONDecodeError, TypeError, ValueError):
            result_summary = "联网搜索已返回结果，但无法解析结果摘要"

    # 知识库检索：只保留命中数量和来源
    elif tool_name == "search_knowledge_base":
        try:
            data = json.loads(result)

            if isinstance(data, dict):
                results = data.get("results", [])

                if not isinstance(results, list):
                    results = []

                sources = list(dict.fromkeys(
                    item.get("source", "未知")
                    for item in results
                    if isinstance(item, dict)
                ))

                result_summary = (
                    f"知识库命中数量：{len(results)}\n"
                    f"资料来源：{'；'.join(sources[:5]) or '无'}"
                )

        except (json.JSONDecodeError, TypeError, ValueError):
            result_summary = "知识库检索已返回结果，但无法解析结果摘要"

    # 其他 MCP 工具：保留有限长度的结果摘要
    if not result_summary:
        if isinstance(result, str):
            result_summary = result
        else:
            try:
                result_summary = json.dumps(
                    result,
                    ensure_ascii=False,
                    default=str,
                )
            except (TypeError, ValueError):
                result_summary = str(result)

        result_summary = result_summary[:400]

        if len(str(result)) > 400:
            result_summary += "……（已截断）"

    entry["result_summary"] = result_summary

    # 工具调用成功，但后续处理失败
    if processing_error is not None:
        entry["processing_error"] = str(processing_error)[:500]

    if answer_generation_error is not None:
        entry["answer_generation_error"] = str(
            answer_generation_error
        )[:500]

    return entry



def execute(state):
    action = state["action"]
    action_type = action["action"]
    question = state["question"]
    # =====================
    # RAG
    # =====================

    # =====================
    # RAG
    # =====================
    if action_type == "rag":
        # 优先执行 Planner 指定的当前任务
        current_task = state.get("current_task")

        task = (
            current_task.strip()
            if isinstance(current_task, str) and current_task.strip()
            else question
        )

        log(
            "RAG执行任务",
            task
        )

        # 使用当前任务进行知识检索
        retrieval = retrieve_knowledge(task)

        log(
            "检索结果",
            retrieval
        )


                # 没有可靠检索结果时，直接返回，不调用 LLM
        if not retrieval.get("results"):

            answer = (
                "知识库中没有检索到与这个问题足够相关的资料，"
                "因此我目前无法依据知识库可靠回答这个问题。"
            )

            log(
                "RAG无可靠检索结果",
                {
                    "task": task,
                    "answer": answer
                }
            )

            return {
                "source": "rag",
                "memory_used": state.get("memory_used", False),
                "observation": {
                    "observation": "知识库没有检索到可靠的相关资料。",
                    "answer": answer
                },
                "answer": answer,
                "retry_count": state.get("retry_count", 0)
            }


        context = "\n\n".join(
            (
            f"来源：{item.get('source') or '未知'}\n"
            f"页码：{item.get('page') or '未知'}\n"
            f"内容：{item['content']}"
            )
            for item in retrieval["results"]
        )

        messages = [
            {
                "role": "system",
                "content": """
你是AI学习助手。

回答规则：
1. 优先参考检索资料。
2. 当前任务是本轮需要完成的具体目标。
3. 围绕当前任务回答，不要提前展开后续计划步骤。
4. 技术问题可以结合已有知识回答。
5. 不得编造检索资料中没有的用户个人信息。
6. 如果资料不足，可以结合可靠的技术知识回答，并明确区分资料内容与补充解释。
7. 使用清晰、自然的中文。
"""
            },
            {
                "role": "user",
                "content": f"""
用户的原始问题：
{question}

Planner当前任务：
{task}

参考资料：
{context}

请优先完成Planner当前任务。如果原始问题还有其他部分需要处理，留给后续步骤。
"""
            }
        ]

        result = call_llm(messages)
        answer = result["message"]["content"]

        return {
            "source": "rag",
            "memory_used": state.get("memory_used", False),
            "observation": {
                "observation": context,
                "answer": answer
            },
            "answer": answer,
            "retry_count": state.get("retry_count", 0)
        }

    # =====================
    # Memory
    # =====================
    elif action_type == "memory":
        user_id = "user_001"
        user_memory = get_user_memory(
            user_id
        )
        log(
            "长期记忆",
            user_memory
        )
        messages = [
            {
                "role": "system",
                "content":
                    """
你是AI学习助手。
只能根据长期记忆回答。
禁止编造。
"""
            },
            {
                "role": "user",
                "content":
                    f"""
长期记忆：
{user_memory}
问题：
{question}
"""
            }
        ]
        result = call_llm(
            messages
        )
        answer = result["message"]["content"]
        return {
            "source": "memory",
            "memory_used": True,
            "observation": {
                "observation":
                    user_memory,
                "answer":
                    answer
            },
            "answer":
                answer,
            "retry_count": state.get("retry_count", 0)
        }
    # =====================
    # MCP
    # =====================


    elif action_type == "mcp":
        tool_name = action.get("tool")
        args = action.get("args", {})

        log("调用MCP工具", tool_name)
        log("MCP参数", args)

        # 联网搜索次数独立管理
        current_web_search_count = (
            state.get("web_search_count", 0) or 0
        )

        is_web_search = tool_name == "search_web"

        new_web_search_count = (
            current_web_search_count + 1
            if is_web_search
            else current_web_search_count
        )

        web_evidence = list(
            state.get("web_evidence") or []
        )

        try:
            result = call_mcp_tool(
                tool_name,
                args
            )

        except Exception as e:
            error_message = f"MCP调用失败: {e}"

            log("MCP错误", error_message)

            return {
                "source": "mcp",
                "observation": {
                    "observation": error_message,
                    "answer": ""
                },
                "error": error_message,
                "has_error": True,
                "tool_history": state.get("tool_history", []) + [
                    _build_tool_history_entry(
                        tool_name,
                        args,
                        error=error_message,
                    )
                ],
                "answer": "",
                "web_search_count": new_web_search_count,
                "web_evidence": web_evidence
            }

        log("MCP原始结果", result)

        tool_result = result

        # =================================
        # 联网搜索：保存原始证据
        # =================================
        if is_web_search:

            new_evidence = []

            try:
                search_data = json.loads(result)

                if not isinstance(search_data, dict):
                    raise ValueError("搜索结果必须是 JSON 对象")

                if search_data.get("error"):
                    raise ValueError(
                        f"Tavily 返回错误: {search_data['error']}"
                    )

                results = search_data.get("results")

                if not isinstance(results, list):
                    raise ValueError("搜索结果缺少 results 列表")

                current_query = search_data.get(
                    "query",
                    args.get("query", "")
                )

                new_evidence = []

                # 累计证据限制
                MAX_WEB_EVIDENCE = 10
                MAX_CONTENT_LENGTH = 2000

                # 获取下一个可用 ID，保证 ID 持续递增
                next_evidence_id = max(
                    (
                        evidence.get("id", 0)
                        for evidence in web_evidence
                        if isinstance(evidence, dict)
                        and isinstance(evidence.get("id"), int)
                    ),
                    default=0
                ) + 1

                for item in results:
                    if not isinstance(item, dict):
                        continue

                    content = str(item.get("content") or "")

                    # 单条证据正文长度限制
                    if len(content) > MAX_CONTENT_LENGTH:
                        content = content[:MAX_CONTENT_LENGTH] + "\n[正文已截断]"

                    # 没有实际内容的结果不作为证据
                    if not content.strip():
                        continue

                    evidence = {
                        "id": next_evidence_id,
                        "title": item.get("title") or "",
                        "url": item.get("url") or "",
                        "content": content,
                        "score": item.get("score")
                    }

                    new_evidence.append(evidence)
                    next_evidence_id += 1

                # 保留此前搜索结果，追加本次结果
                web_evidence.extend(new_evidence)

                # 超过上限时，淘汰最早的证据，保留最新的 10 条
                dropped_evidence_count = max(
                    0,
                    len(web_evidence) - MAX_WEB_EVIDENCE
                )

                if dropped_evidence_count:
                    web_evidence[:] = web_evidence[-MAX_WEB_EVIDENCE:]

                log(
                    "WEB EVIDENCE SAVED",
                    {
                        "query": current_query,
                        "search_count": new_web_search_count,
                        "new_evidence_count": len(new_evidence),
                        "total_evidence_count": len(web_evidence),
                        "dropped_evidence_count": dropped_evidence_count
                    }
                )

                tool_result = json.dumps(
                    {
                        "query": current_query,
                        "results": new_evidence
                    },
                    ensure_ascii=False,
                    indent=2
                )

            except (json.JSONDecodeError, ValueError, TypeError) as e:
                error_message = f"联网搜索结果解析失败: {e}"

                log("WEB SEARCH PARSE ERROR", error_message)

                return {
                    "source": "mcp",
                    "observation": {
                        "observation": error_message,
                        "answer": ""
                    },
                    "error": error_message,
                    "has_error": True,
                    "tool_history": state.get("tool_history", []) + [
                        _build_tool_history_entry(
                            tool_name,
                            args,
                            result=result,
                            processing_error=error_message,
                        )
                    ],
                    "web_search_count": new_web_search_count,
                    "web_evidence": web_evidence,
                    "new_web_evidence": new_evidence,
                    "answer": ""
                }

        # =================================
        # 本地知识库检索结果整理
        # =================================
        elif tool_name == "search_knowledge_base":

            try:
                retrieval = json.loads(result)

                if not isinstance(retrieval, dict):
                    raise ValueError("检索结果必须是字典")

                if not isinstance(retrieval.get("results"), list):
                    raise ValueError("检索结果缺少 results 列表")

                formatted_results = []

                for item in retrieval["results"]:
                    if not isinstance(item, dict):
                        continue

                    formatted_results.append(
                        f"排名：{item.get('rank')}\n"
                        f"来源：{item.get('source') or '未知'}\n"
                        f"页码：{item.get('page') or '未知'}\n"
                        f"内容：{item.get('content', '')}"
                    )

                tool_result = "\n\n".join(formatted_results)

                if not formatted_results:
                    tool_result = "知识库中没有找到相关内容。"

            except (json.JSONDecodeError, ValueError, TypeError) as e:
                error_message = f"MCP知识库结果解析失败: {e}"

                log("MCP结果解析错误", error_message)

                return {
                    "source": "mcp",
                    "observation": {
                        "observation": error_message,
                        "answer": ""
                    },
                    "error": error_message,
                    "has_error": True,
                    "tool_history": state.get("tool_history", []) + [
                        _build_tool_history_entry(
                            tool_name,
                            args,
                            result=result,
                            processing_error=error_message,
                        )
                    ],
                    "answer": "",
                    "web_search_count": new_web_search_count,
                    "web_evidence": web_evidence
                }


        # =================================
        # 生成候选答案
        # =================================

        if is_web_search:

            # 使用累计证据，而不是只使用本次搜索结果
            accumulated_evidence = web_evidence

            if not accumulated_evidence:
                answer = (
                    "目前没有获取到包含有效内容的网页，"
                    "无法生成可靠的候选答案。"
                )

            else:
                # 候选答案只使用压缩后的证据，原始累计证据不做修改
                prompt_evidence = []
                seen_urls = set()

                MAX_EVIDENCE_ITEMS = 6
                MAX_CONTENT_CHARS = 800
                MAX_TOTAL_CONTENT_CHARS = 4800

                total_content_chars = 0

                for item in accumulated_evidence:
                    if not isinstance(item, dict):
                        continue

                    url = str(item.get("url", "")).strip()
                    content = str(item.get("content", "")).strip()

                    if not url or not content:
                        continue

                    # 相同 URL 只保留一次
                    if url in seen_urls:
                        continue

                    if len(prompt_evidence) >= MAX_EVIDENCE_ITEMS:
                        break

                    remaining_chars = (
                        MAX_TOTAL_CONTENT_CHARS - total_content_chars
                    )

                    if remaining_chars <= 0:
                        break

                    content = content[:min(
                        MAX_CONTENT_CHARS,
                        remaining_chars,
                    )]

                    if not content:
                        continue

                    seen_urls.add(url)

                    compact_item = {
                        "id": item.get("id"),
                        "title": item.get("title", ""),
                        "url": url,
                        "content": content,
                    }

                    if item.get("score") is not None:
                        compact_item["score"] = item.get("score")

                    prompt_evidence.append(compact_item)
                    total_content_chars += len(content)

                evidence_text = json.dumps(
                    prompt_evidence,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    default=str,
                )

                log(
                    "WEB ANSWER EVIDENCE COMPRESSION",
                    {
                        "original_evidence_count": len(accumulated_evidence),
                        "prompt_evidence_count": len(prompt_evidence),
                        "unique_url_count": len(seen_urls),
                        "original_content_chars": sum(
                            len(str(item.get("content", "")))
                            for item in accumulated_evidence
                            if isinstance(item, dict)
                        ),
                        "compressed_content_chars": total_content_chars,
                    },
                )

                messages = [
                    {
                        "role": "system",
                        "content": """
你是 AI 学习助手，负责根据联网搜索结果直接回答用户问题。

回答规则：
1. 优先回答用户真正询问的内容。
2. 只能依据提供的网页搜索证据，不得编造事实。
3. 使用简洁、自然、清晰的中文。
4. 对重要事实，在对应内容后标注来源链接，使用 Markdown 格式：[网页标题](网页URL)。
5. 来源标题和 URL 必须来自提供的搜索证据，不得自行编造或修改。
6. 如果多个来源支持同一事实，可以列出多个来源。
7. 如果不同来源存在冲突，明确指出冲突，不要擅自认定其中一种说法正确。
8. 如果现有证据不足以回答问题，明确说明哪些内容无法确认，不要猜测。
9. 不要输出候选答案、待核验答案或内部处理过程。
10. 结尾可以列出主要参考来源，但不要重复堆砌无关链接。
"""
                    },
                    {
                        "role": "user",
                        "content": f"""
用户问题：
{question}

本次搜索查询：
{current_query}

累计搜索次数：
{new_web_search_count}

累计搜索证据：
{evidence_text}

请综合全部证据，直接生成面向用户的最终回答，并标注真实网页来源。
"""
                    }
                ]

                # 记录候选答案生成前的 Prompt 规模
                evidence_chars = total_content_chars

                prompt_chars = sum(
                    len(message.get("content", ""))
                    for message in messages
                )

                log(
                    "WEB ANSWER PROMPT STATS",
                    {
                        "original_evidence_count": len(accumulated_evidence),
                        "prompt_evidence_count": len(prompt_evidence),
                        "evidence_chars": evidence_chars,
                        "prompt_chars": prompt_chars,
                        "question_chars": len(question),
                        "query_chars": len(current_query),
                    }
                )


                try:
                    answer_chunks = []
                    stream_metadata = {}

                    for chunk in stream_llm(
                        messages,
                        num_predict=4096,
                        metadata_callback=stream_metadata.update,
                    ):
                        answer_chunks.append(chunk)

                    answer = "".join(answer_chunks).strip()

                    log(
                        "WEB SEARCH CANDIDATE ANSWER DIAGNOSTICS",
                        {
                            "answer_chars": len(answer),
                            "done_received": stream_metadata.get("done_received"),
                            "done_reason": stream_metadata.get("done_reason"),
                            "eval_count": stream_metadata.get("eval_count"),
                        },
                    )

                    if not answer:
                        raise ValueError("流式候选答案生成结果为空")

                    if not stream_metadata.get("done_received"):
                        raise ValueError("候选答案生成未收到模型结束信号")

                    if stream_metadata.get("done_reason") != "stop":
                        raise ValueError(
                            "候选答案生成未正常结束，"
                            f"done_reason={stream_metadata.get('done_reason')}"
                        )

                    log("WEB SEARCH CANDIDATE ANSWER", answer)
                except Exception as e:
                    error_message = f"联网搜索候选答案生成失败: {e}"

                    log("WEB SEARCH ANSWER ERROR", error_message)

                    answer = ""

                    return {
                        "source": "mcp",
                        "memory_used": state.get("memory_used", False),
                        "observation": {
                            "observation": error_message,
                            "answer": ""
                        },
                        "tool_history": state.get("tool_history", []) + [
                            _build_tool_history_entry(
                                tool_name,
                                args,
                                result=result,
                                answer_generation_error=error_message,
                            )
                        ],
                        "has_error": True,
                        "error": error_message,
                        "error_type": "candidate_answer_generation",
                        "retry_count": state.get("retry_count", 0),
                        "web_search_count": new_web_search_count,
                        "web_evidence": web_evidence,
                        "new_web_evidence": new_evidence,
                        "answer": answer
                    }


            return {
                "source": "mcp",
                "memory_used": state.get("memory_used", False),
                "observation": {
                    "observation": tool_result,
                    "answer": answer
                },
                "tool_history": state.get("tool_history", []) + [
                    _build_tool_history_entry(
                        tool_name,
                        args,
                        result=result,
                    )
                ],
                "has_error": False,
                "error": None,
                "retry_count": state.get("retry_count", 0),
                "web_search_count": new_web_search_count,
                "web_evidence": web_evidence,
                "new_web_evidence": new_evidence,
                "answer": answer
                            }


        # =================================
        # 其他 MCP 工具：保持原有逻辑
        # =================================

        messages = [
            {
                "role": "system",
                "content": """
你是AI学习助手。
你的任务：
根据工具查询结果回答用户问题。
回答规则：
1. 优先回答用户真正询问的内容。
2. 不输出工具原始格式。
3. 不说“根据工具结果”。
4. 不添加资料之外的信息。
5. 不夸张描述人物。
6. 使用简洁自然的中文回答。
"""
            },
            {
                "role": "user",
                "content": f"""
用户问题：
{question}

工具查询结果：
{tool_result}

请生成最终回答。
"""
            }
        ]

        answer = ""

        try:
            final_result = call_llm(
                messages,
                num_predict=768,
            )
            answer = final_result["message"]["content"]

        except Exception as e:
            error_message = f"联网搜索候选答案生成失败: {e}"

            log("WEB SEARCH ANSWER ERROR", error_message)

            return {
                "source": "mcp",
                "memory_used": state.get("memory_used", False),
                "observation": {
                    "observation": error_message,
                    "answer": ""
                },
                "tool_history": state.get("tool_history", []) + [
                    _build_tool_history_entry(
                        tool_name,
                        args,
                        result=result,
                        answer_generation_error=error_message,
                    )
                ],
                "has_error": True,
                "error": error_message,
                "error_type": "candidate_answer_generation",
                "retry_count": state.get("retry_count", 0),
                "web_search_count": new_web_search_count,
                "web_evidence": web_evidence,
                "answer": ""
            }

        return {
            "source": "mcp",
            "memory_used": state.get("memory_used", False),
            "observation": {
                "observation": tool_result,
                "answer": answer
            },
            "tool_history": state.get("tool_history", []) + [
                _build_tool_history_entry(
                    tool_name,
                    args,
                    result=result,
                )
            ],
            "has_error": False,
            "error": None,
            "retry_count": state.get("retry_count", 0),
            "web_search_count": new_web_search_count,
            "web_evidence": web_evidence,
            "answer": answer
        }


        # =====================
        # MCP结果整理
        # =====================
        messages = [
            {
                "role":
                    "system",
                "content":
                    """
你是AI学习助手。
你的任务：
根据工具查询结果回答用户问题。
回答规则：
1. 优先回答用户真正询问的内容。
2. 不输出工具原始格式。
3. 不说“根据工具结果”。
4. 不添加资料之外的信息。
5. 不夸张描述人物。
6. 使用简洁自然的中文回答。
"""
            },
            {
                "role":
                    "user",
                "content":
                    f"""
用户问题：
{question}
工具查询结果：
{result}
请生成最终回答。
"""
            }
        ]
        final_result = call_llm(
            messages
        )
        answer = final_result["message"]["content"]
        return {
            "source":
                "mcp",
            "memory_used":
                state.get(
                    "memory_used",
                    False
                ),
            "observation": {
                "observation":
                    result,
                "answer":
                    answer
            },
            "tool_history": state.get("tool_history", []) + [
                _build_tool_history_entry(
                    tool_name,
                    args,
                    result=result,
                )
            ],
            "has_error":
                False,
            "error":
                None,
            "retry_count": state.get("retry_count", 0), # 修复：不再硬编码0
            "answer":
                answer
        }
        # =====================
    # 本地 Tool
    # =====================
    elif action_type == "tool":
        tool_name = action.get("tool")
        args = action.get("args", {})

        log("调用本地工具", tool_name)
        log("工具参数", args)

        # 1. 检查工具是否存在
        if tool_name not in tool_registry:
            error_message = f"不存在工具: {tool_name}"

            log("本地工具错误", error_message)

            return {
                "source": "tool",
                "observation": {
                    "observation": error_message,
                    "answer": ""
                },
                "answer": "",
                "has_error": True,
                "error": error_message
            }

        # 2. 执行本地工具
        tool_function = tool_registry[tool_name]

        try:
            result = tool_function(**args)

        except Exception as e:
            error_message = f"本地工具执行失败: {e}"

            log("本地工具错误", error_message)

            return {
                "source": "tool",
                "observation": {
                    "observation": error_message,
                    "answer": ""
                },
                "answer": "",
                "has_error": True,
                "error": error_message
            }

        # 3. 工具执行成功
        log("本地工具执行成功", result)

        return {
            "source": "tool",
            "observation": {
                "observation": result,
                "answer": str(result)
            },
            "answer": str(result),
            "has_error": False,
            "error": None,
            "retry_count": state.get("retry_count", 0)
        }
    # =====================
    # Chat
    # =====================

    # =====================
    # Chat
    # =====================

    elif action_type == "chat":
        # 优先使用 Planner 当前步骤作为任务
        current_task = state.get("current_task")

        task = (
            current_task.strip()
            if isinstance(current_task, str) and current_task.strip()
            else question
        )

        # 当前步骤验收重试时，不使用上一次失败的结果
        if state.get("plan_step_feedback"):
            previous_result = "上一次执行结果未通过验收，请重新完成当前任务。"
        else:
            observation = state.get("observation")
            source = state.get("source")

            if isinstance(observation, dict):
                # Memory 优先使用原始记忆，避免二次生成的回答掩盖原始数据
                if source == "memory":
                    previous_result = (
                        observation.get("observation")
                        or observation.get("answer")
                        or "暂无上一步执行结果"
                    )
                else:
                    previous_result = (
                        observation.get("answer")
                        or observation.get("observation")
                        or "暂无上一步执行结果"
                    )
            else:
                previous_result = (
                    str(observation)
                    if observation
                    else "暂无上一步执行结果"
                )
        # 读取此前步骤成功获取的 RAG 和 Memory 证据
        evidence_results = state.get("evidence_results") or []

        retrieval_evidence = [
            {
                "step": item.get("step"),
                "task": item.get("task"),
                "source": item.get("source"),
                "observation": item.get("observation"),
                "answer": item.get("answer"),
            }
            for item in evidence_results
            if isinstance(item, dict)
            and item.get("source") in ("rag", "memory")
        ]

        evidence_context = (
            json.dumps(
                retrieval_evidence,
                ensure_ascii=False,
                indent=2
            )
            if retrieval_evidence
            else "暂无此前步骤的检索证据"
        )

        # 构造系统提示
        system_message = """
你是 AI Study Agent，一名能够自然交流、解答问题并执行学习任务的 AI 助手。

你需要根据用户意图和 Planner 当前步骤完成工作。

一、多轮对话上下文
1. 必须结合此前用户与助手的对话理解当前问题。
2. 如果用户使用“它”“这个”“哪个游戏”“刚才说的”等指代表达，
   必须优先结合最近的对话确定指代对象。
3. 如果用户是在追问助手上一轮回答中的内容，
   必须承接上一轮回答，不要假装没有提供过相关信息。
4. 不要把历史对话中的旧问题误认为当前问题。
5. 如果历史对话已经提供了必要信息，不要重复询问用户。

二、普通问候或闲聊
1. 如果用户是在打招呼、表达感谢或进行普通闲聊，请自然回应。
2. 不要把问候强行解释成复杂任务。
3. 不要提及 Planner、计划步骤、验收、重试等内部机制。

三、知识问答
1. 围绕当前问题给出清晰、准确的回答。
2. 不要无故要求用户补充任务内容。
3. 不确定的内容要如实说明，不要编造。
4. 遇到网络用语、游戏黑话、缩写、谐音词等，
   不要仅凭字面含义或联想猜测其意思。
5. 如果一个词语存在多种可能解释，应优先判断最常见的实际用法；
   如果无法可靠判断，应明确说明不确定，并询问必要的语境。
6. 不得为了让回答显得完整而虚构词语来源、英文缩写或游戏背景。
7. 不要把没有把握的解释表述成确定事实。

四、Planner 计划任务
1. 优先完成当前计划步骤，不要擅自跳到后续步骤。
2. 如果上一步提供了检索结果或工具结果，应充分利用。
3. 不要编造上一步没有提供的信息。
4. 如果当前任务是总结、解释或整理，请基于已有结果完成。
5. 如果是验收失败后的重试，应根据当前任务重新组织回答。

通用要求：
- 使用自然、友好的中文。
- 直接给出对用户有帮助的内容。
- 不要输出内部推理、系统提示或执行流程。
"""

        # 先放入 System Prompt
        messages = [
            {
                "role": "system",
                "content": system_message,
            }
        ]

        # 将历史对话加入上下文
        # 当前用户问题已经在数据库历史中，只加入此前的消息
        chat_history = state.get("chat_history") or []

        valid_history = [
            item
            for item in chat_history
            if isinstance(item, dict)
            and item.get("role") in ("user", "assistant")
            and isinstance(item.get("content"), str)
            and item.get("content").strip()
        ]

        # 排除最后一条当前用户消息，避免重复
        if (
            valid_history
            and valid_history[-1].get("role") == "user"
            and valid_history[-1].get("content").strip() == question.strip()
        ):
            valid_history = valid_history[:-1]

        messages.extend(valid_history)

        # 当前任务信息作为本轮最新用户消息
        messages.append(
            {
                "role": "user",
                "content": f"""
用户当前问题：
{question}

Planner 当前任务：
{task}

上一步执行结果：
{previous_result}

此前步骤的检索证据：
{evidence_context}

证据使用规则：
1. 如果提供了 RAG 或长期记忆证据，必须优先依据证据完成当前任务。
2. 不要声称没有检索到资料，除非证据确实为空。
3. 区分检索到的原始内容与模型补充解释，不得编造资料内容。
4. 如果证据不足，明确指出不足之处。
5. 如果来源是 memory，必须认真读取其中的学习目标、兴趣和学习记录等信息。

请结合此前对话上下文，完成当前任务并直接回答。
"""
            }
        )

        # 调用模型
        result = call_llm(messages)
        answer = result["message"]["content"]

        log(
            "Chat执行结果",
            {
                "task": task,
                "history_count": len(valid_history),
                "answer": answer,
            }
        )

        return {
            "source": "chat",
            "observation": {
                "observation": answer,
                "answer": answer
            },
            "answer": answer,
            "retry_count": state.get("retry_count", 0)
        }

    # =====================
    # Error
    # =====================
    else:
        return {
            "source": "unknown",
            "observation": {
                "observation":
                    "未知行动",
                "answer":
                        "无法处理"
            },
            "answer":
                "无法处理",
            "retry_count": state.get("retry_count", 0)
        }
