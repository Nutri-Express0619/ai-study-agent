
from threading import RLock
from copy import deepcopy

from config import SYSTEM_PROMPT


# 每个会话独立保存聊天历史
# 结构：
# {
#     "session_id_1": [
#         {"role": "system", "content": "..."},
#         {"role": "user", "content": "..."}
#     ],
#     "session_id_2": [...]
# }
_sessions = {}

# 保证多请求同时操作时，内存数据不会发生简单的并发读写冲突
_lock = RLock()

# 兼容旧代码：未传 session_id 时使用默认会话
DEFAULT_SESSION_ID = "default"


def create_session(session_id):
    """
    创建一个新的聊天会话。

    每个新会话都会拥有独立的聊天历史，
    并自动初始化 system prompt。
    """
    if not session_id:
        raise ValueError("session_id 不能为空")

    with _lock:
        if session_id not in _sessions:
            _sessions[session_id] = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                }
            ]

        return deepcopy(_sessions[session_id])


def add_message(role, content, session_id=DEFAULT_SESSION_ID):
    """
    向指定会话添加一条消息。

    为兼容旧代码，session_id 默认使用 default。
    """
    if not session_id:
        raise ValueError("session_id 不能为空")

    with _lock:
        if session_id not in _sessions:
            _sessions[session_id] = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                }
            ]

        _sessions[session_id].append({
            "role": role,
            "content": content
        })


def get_messages(session_id=DEFAULT_SESSION_ID):
    """
    获取指定会话的聊天历史。

    返回副本，避免外部代码直接修改内部数据。
    """
    with _lock:
        if session_id not in _sessions:
            _sessions[session_id] = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                }
            ]

        return deepcopy(_sessions[session_id])


def clear_memory(session_id=DEFAULT_SESSION_ID):
    """
    清空指定会话的聊天历史。

    只重置指定会话，不影响其他会话。
    """
    if not session_id:
        raise ValueError("session_id 不能为空")

    with _lock:
        _sessions[session_id] = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        ]


def delete_session(session_id):
    """
    删除指定会话及其聊天历史。
    """
    if not session_id:
        raise ValueError("session_id 不能为空")

    with _lock:
        _sessions.pop(session_id, None)


def list_sessions():
    """
    获取当前所有会话 ID。
    """
    with _lock:
        return list(_sessions.keys())
