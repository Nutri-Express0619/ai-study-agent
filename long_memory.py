import copy
import json
import os
import tempfile
import threading

from agent.logger import log


MEMORY_FILE = "storage/user_memory.json"

# 保护长期记忆文件的线程锁
# 使用 RLock，允许同一线程重复获取锁
MEMORY_LOCK = threading.RLock()


def load_memory():
    """读取长期记忆。"""

    with MEMORY_LOCK:
        if not os.path.exists(MEMORY_FILE):
            return {}

        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)


def save_memory(memory):
    """通过临时文件和原子替换保存长期记忆。"""

    with MEMORY_LOCK:
        directory = os.path.dirname(MEMORY_FILE) or "."
        os.makedirs(directory, exist_ok=True)

        temp_path = None

        try:
            # 在正式文件所在目录创建临时文件
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=directory,
                prefix=".user_memory_",
                suffix=".tmp",
                delete=False
            ) as f:
                temp_path = f.name

                json.dump(
                    memory,
                    f,
                    ensure_ascii=False,
                    indent=4
                )

                # 确保文件内容刷新到操作系统
                f.flush()
                os.fsync(f.fileno())

            # 原子替换正式文件
            os.replace(temp_path, MEMORY_FILE)
            temp_path = None

        finally:
            # 如果写入或替换失败，清理临时文件
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)


def init_user(memory, user_id):
    """初始化用户记忆结构。"""

    if user_id not in memory:
        memory[user_id] = {
            "name": "",
            "nickname": "",
            "hobbies": [],
            "goal": ""
        }

    default_fields = {
        "name": "",
        "nickname": "",
        "hobbies": [],
        "goal": ""
    }

    for field, value in default_fields.items():
        if field not in memory[user_id]:
            memory[user_id][field] = value


def make_result(success, message, changed=False):
    return {
        "success": success,
        "message": message,
        "changed": changed
    }


# =====================
# 新增记忆
# =====================

def add_memory(user_id, key, value):
    if not user_id or not key:
        return make_result(False, "用户ID或记忆字段不能为空")

    if value is None or value == "":
        log("空记忆，不保存", value)
        return make_result(False, "记忆内容不能为空")

    with MEMORY_LOCK:
        memory = load_memory()
        init_user(memory, user_id)

        if key not in memory[user_id]:
            memory[user_id][key] = []

        current = memory[user_id][key]

        if isinstance(current, list):
            if value in current:
                log("记忆已存在，不重复保存", value)
                return make_result(
                    True,
                    "记忆已存在，无需重复保存"
                )

            current.append(value)

        else:
            if current == value:
                return make_result(
                    True,
                    "记忆已存在，无需重复保存"
                )

            memory[user_id][key] = value

        save_memory(memory)

        log(
            "保存memory完成",
            {"key": key, "value": value}
        )

        return make_result(True, "记忆添加成功", True)


# =====================
# 修改记忆
# =====================

def update_memory(user_id, key, old_value, new_value):
    if not user_id or not key:
        return make_result(False, "用户ID或记忆字段不能为空")

    if new_value is None or new_value == "":
        return make_result(False, "新记忆内容不能为空")

    with MEMORY_LOCK:
        memory = load_memory()
        init_user(memory, user_id)

        if key not in memory[user_id]:
            log("不存在该记忆字段", key)
            return make_result(False, "不存在该记忆字段")

        current = memory[user_id][key]

        if isinstance(current, list):
            if old_value not in current:
                log("没有找到旧记忆", old_value)
                return make_result(
                    False,
                    "没有找到需要修改的旧记忆"
                )

            index = current.index(old_value)

            if old_value == new_value:
                return make_result(
                    True,
                    "新旧记忆相同，无需修改"
                )

            current.pop(index)

            if new_value not in current:
                current.append(new_value)

        else:
            if current != old_value:
                log("没有找到旧记忆", old_value)
                return make_result(
                    False,
                    "没有找到需要修改的旧记忆"
                )

            if current == new_value:
                return make_result(
                    True,
                    "新旧记忆相同，无需修改"
                )

            memory[user_id][key] = new_value

        save_memory(memory)

        log(
            "记忆更新成功",
            {"old": old_value, "new": new_value}
        )

        return make_result(True, "记忆更新成功", True)


# =====================
# 删除记忆
# =====================

def delete_memory(user_id, key, value):
    if not user_id or not key:
        return make_result(False, "用户ID或记忆字段不能为空")

    with MEMORY_LOCK:
        memory = load_memory()
        init_user(memory, user_id)

        if key not in memory[user_id]:
            log("不存在该字段", key)
            return make_result(False, "不存在该记忆字段")

        current = memory[user_id][key]

        if isinstance(current, list):
            if value not in current:
                log("没有找到需要删除的记忆", value)
                return make_result(
                    False,
                    "没有找到需要删除的记忆"
                )

            current.remove(value)

        else:
            if current != value:
                log("没有找到需要删除的记忆", value)
                return make_result(
                    False,
                    "没有找到需要删除的记忆"
                )

            memory[user_id][key] = ""

        save_memory(memory)

        log(
            "记忆删除成功",
            {"key": key, "value": value}
        )

        return make_result(True, "记忆删除成功", True)


# =====================
# 查询用户记忆
# =====================

def get_user_memory(user_id):
    """获取用户长期记忆，返回深拷贝，避免外部修改内部数据。"""

    with MEMORY_LOCK:
        memory = load_memory()
        user_memory = memory.get(user_id, {})

        return copy.deepcopy(user_memory)
