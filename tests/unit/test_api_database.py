import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import database
import memory
from fastapi_app import app


class ApiDatabaseTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        base_dir = Path(self.temp_dir.name)
        self.db_path = base_dir / "test.db"

        dir_patch = patch.object(database, "DATABASE_DIR", base_dir)
        path_patch = patch.object(database, "DATABASE_PATH", self.db_path)

        dir_patch.start()
        path_patch.start()

        self.addCleanup(path_patch.stop)
        self.addCleanup(dir_patch.stop)

        database.initialize_database()
        self.client = TestClient(app)

    def test_session_crud(self):
        create_response = self.client.post("/sessions")

        self.assertEqual(create_response.status_code, 200)

        session_id = create_response.json()["session_id"]

        list_response = self.client.get("/sessions")

        self.assertEqual(list_response.status_code, 200)
        self.assertIn(
            session_id,
            [
                item["session_id"]
                for item in list_response.json()["sessions"]
            ],
        )

        update_response = self.client.patch(
            f"/sessions/{session_id}",
            json={"title": "验收会话", "pinned": True},
        )

        self.assertEqual(update_response.status_code, 200)
        self.assertEqual(
            update_response.json()["session"]["title"],
            "验收会话",
        )
        self.assertTrue(update_response.json()["session"]["pinned"])

        delete_response = self.client.delete(f"/sessions/{session_id}")

        self.assertEqual(delete_response.status_code, 200)

        missing_response = self.client.get(
            f"/sessions/{session_id}/messages"
        )

        self.assertEqual(missing_response.status_code, 404)

    def test_message_persistence_after_reopen(self):
        session_id = "persistence-session"

        memory.create_session(session_id)
        memory.add_message(
            "user",
            "请只回复两个字：收到",
            session_id=session_id,
        )
        memory.add_message(
            "assistant",
            "收到",
            session_id=session_id,
        )

        messages = memory.get_messages(session_id)
        contents = [item["content"] for item in messages]

        self.assertIn("请只回复两个字：收到", contents)
        self.assertIn("收到", contents)

        connection = sqlite3.connect(self.db_path)
        rows = connection.execute(
            "SELECT role, content FROM messages WHERE session_id = ?",
            (session_id,),
        ).fetchall()
        connection.close()

        self.assertEqual(len(rows), 3)
        self.assertEqual(
            {row[0] for row in rows},
            {"system", "user", "assistant"},
        )

    def test_delete_cascade(self):
        session_id = "cascade-session"

        memory.create_session(session_id)
        memory.add_message("user", "第一条", session_id=session_id)
        memory.delete_session(session_id)

        connection = sqlite3.connect(self.db_path)
        orphan_count = connection.execute(
            """
            SELECT COUNT(*) FROM messages
            WHERE session_id NOT IN (SELECT session_id FROM sessions)
            """
        ).fetchone()[0]
        session_count = connection.execute(
            "SELECT COUNT(*) FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()[0]
        connection.close()

        self.assertEqual(orphan_count, 0)
        self.assertEqual(session_count, 0)


if __name__ == "__main__":
    unittest.main()
