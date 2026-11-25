
from copy import deepcopy

from config import SYSTEM_PROMPT

from database import (
    initialize_database,
    create_session_record,
    session_exists,
    list_session_records,
    delete_session_record,
    insert_message,
    get_message_records,
    clear_message_records,
)


DEFAULT_SESSION_ID = "default"


# ============================
# 初始化数据库
# ============================

initialize_database()


# ============================
# 内部辅助函数
# ============================

def _validate_session_id(session_id):
    """检查会话 ID 是否有效。"""

    if not session_id:
        raise ValueError("session_id 不能为空")


def _ensure_session(session_id):
    """
    确保会话存在。

    如果会话不存在：
    1. 创建会话记录
    2. 写入 System Prompt
    """

    _validate_session_id(session_id)

    if not session_exists(session_id):
        create_session_record(session_id)

        insert_message(
            session_id,
            "system",
            SYSTEM_PROMPT,
        )


# ============================
# 创建会话
# ============================

def create_session(session_id):
    """创建会话并返回完整消息列表。"""

    _validate_session_id(session_id)

    _ensure_session(session_id)

    return get_messages(session_id)


# ============================
# 添加消息
# ============================

def add_message(
    role,
    content,
    session_id=DEFAULT_SESSION_ID,
    ensure_session=True,
):
    """
    向指定会话添加消息。

    ensure_session=False 时不会自动创建会话，
    用于避免会话被删除后又被写入操作重新创建。
    """

    _validate_session_id(session_id)

    if ensure_session:
        _ensure_session(session_id)

    insert_message(
        session_id,
        role,
        content,
    )


# ============================
# 获取消息
# ============================

def get_messages(session_id=DEFAULT_SESSION_ID, ensure_session=True):
    """
    获取指定会话的全部聊天记录。

    ensure_session=False 时只读取已有记录，
    不会为不存在的会话自动创建记录。
    """

    _validate_session_id(session_id)

    if ensure_session:
        _ensure_session(session_id)

    messages = get_message_records(session_id)

    return deepcopy(messages)


# ============================
# 清空记忆
# ============================

def clear_memory(session_id=DEFAULT_SESSION_ID):
    """
    清空指定会话的聊天记录。

    清空后重新写入 System Prompt。
    """

    _validate_session_id(session_id)

    _ensure_session(session_id)

    clear_message_records(session_id)

    insert_message(
        session_id,
        "system",
        SYSTEM_PROMPT,
    )


# ============================
# 删除会话
# ============================

def delete_session(session_id):
    """删除会话及其全部消息。"""

    _validate_session_id(session_id)

    delete_session_record(session_id)


# ============================
# 获取会话列表
# ============================

def list_sessions():
    """获取所有会话 ID。"""

    sessions = list_session_records()

    return [
        session["session_id"]
        for session in sessions
    ]
