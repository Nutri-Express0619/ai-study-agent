
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3


# ============================
# 数据库路径
# ============================

PROJECT_ROOT = Path(__file__).resolve().parent
DATABASE_DIR = PROJECT_ROOT / "instance"
DATABASE_PATH = DATABASE_DIR / "ai_study.db"


# ============================
# 数据库连接
# ============================

@contextmanager
def get_connection():
    """
    获取 SQLite 数据库连接。

    自动处理事务提交、回滚和连接关闭。
    """

    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(
        DATABASE_PATH,
        timeout=30,
    )

    conn.row_factory = sqlite3.Row

    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")

        yield conn

        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


def get_current_time():
    """获取当前 UTC 时间。"""

    return datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )


# ============================
# 数据库初始化
# ============================

def initialize_database():
    """初始化数据库和数据表。"""

    with get_connection() as conn:

        conn.execute("PRAGMA journal_mode = WAL")

        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '新对话',
                pinned INTEGER NOT NULL DEFAULT 0
                    CHECK (pinned IN (0, 1)),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,

                FOREIGN KEY (session_id)
                REFERENCES sessions(session_id)
                ON DELETE CASCADE
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_messages_session_id
            ON messages(session_id, id)
        """)


# ============================
# 会话操作
# ============================

def create_session_record(session_id, title="新对话"):
    """创建会话记录。"""

    now = get_current_time()

    with get_connection() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO sessions (
                session_id,
                title,
                pinned,
                created_at,
                updated_at
            )
            VALUES (?, ?, 0, ?, ?)
            """,
            (session_id, title, now, now),
        )


def session_exists(session_id):
    """判断会话是否存在。"""

    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT 1
            FROM sessions
            WHERE session_id = ?
            """,
            (session_id,),
        ).fetchone()

    return row is not None


def list_session_records():
    """获取完整会话列表。"""

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                session_id,
                title,
                pinned,
                created_at,
                updated_at
            FROM sessions
            ORDER BY
                pinned DESC,
                updated_at DESC,
                created_at DESC
            """
        ).fetchall()

    return [dict(row) for row in rows]


def get_session_record(session_id):
    """获取单个会话信息。"""

    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT
                session_id,
                title,
                pinned,
                created_at,
                updated_at
            FROM sessions
            WHERE session_id = ?
            """,
            (session_id,),
        ).fetchone()

    return dict(row) if row else None


def update_session_title(session_id, title):
    """更新会话标题。"""

    now = get_current_time()

    with get_connection() as conn:
        cursor = conn.execute(
            """
            UPDATE sessions
            SET title = ?, updated_at = ?
            WHERE session_id = ?
            """,
            (title, now, session_id),
        )

    return cursor.rowcount > 0


def update_session_pinned(session_id, pinned):
    """更新会话置顶状态。"""

    now = get_current_time()

    with get_connection() as conn:
        cursor = conn.execute(
            """
            UPDATE sessions
            SET pinned = ?, updated_at = ?
            WHERE session_id = ?
            """,
            (int(bool(pinned)), now, session_id),
        )

    return cursor.rowcount > 0


def delete_session_record(session_id):
    """删除会话及其关联消息。"""

    with get_connection() as conn:
        cursor = conn.execute(
            """
            DELETE FROM sessions
            WHERE session_id = ?
            """,
            (session_id,),
        )

    return cursor.rowcount > 0


# ============================
# 消息操作
# ============================

def insert_message(session_id, role, content):
    """插入一条聊天消息。"""

    now = get_current_time()

    with get_connection() as conn:

        conn.execute(
            """
            INSERT INTO messages (
                session_id,
                role,
                content,
                created_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (session_id, role, content, now),
        )

        conn.execute(
            """
            UPDATE sessions
            SET updated_at = ?
            WHERE session_id = ?
            """,
            (now, session_id),
        )


def insert_chat_turn(session_id, user_content, assistant_content):
    """
    在一个事务中写入一轮完整对话（用户消息 + AI 回答）。

    只有 AI 成功生成回答后才调用，避免失败请求在历史中留下
    未回答的孤立用户消息。
    """

    now = get_current_time()

    with get_connection() as conn:

        conn.executemany(
            """
            INSERT INTO messages (
                session_id,
                role,
                content,
                created_at
            )
            VALUES (?, ?, ?, ?)
            """,
            [
                (session_id, "user", user_content, now),
                (session_id, "assistant", assistant_content, now),
            ],
        )

        conn.execute(
            """
            UPDATE sessions
            SET updated_at = ?
            WHERE session_id = ?
            """,
            (now, session_id),
        )


def get_message_records(session_id):
    """获取指定会话的全部消息。"""

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT role, content
            FROM messages
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()

    return [dict(row) for row in rows]


def clear_message_records(session_id):
    """清空指定会话的消息。"""

    with get_connection() as conn:
        conn.execute(
            """
            DELETE FROM messages
            WHERE session_id = ?
            """,
            (session_id,),
        )
