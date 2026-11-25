
import hashlib

import chromadb


# 创建持久化 Chroma 客户端
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# 获取或创建知识库
collection = client.get_or_create_collection(
    name="study_notes"
)


def _build_records(chunks, embeddings, file_hash=None):
    """整理 Chunk、Embedding、Metadata 和稳定 ID。"""

    if len(chunks) != len(embeddings):
        raise ValueError(
            "chunks 数量必须与 embeddings 数量一致"
        )

    documents = []
    metadatas = []
    ids = []

    for chunk in chunks:
        text = chunk["text"]
        metadata = chunk["metadata"].copy()

        source = metadata.get("source", "unknown")
        page = metadata.get("page", 0)

        if file_hash is not None:
            metadata["file_hash"] = file_hash

        unique_text = f"{source}|{page}|{text}"

        chunk_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        documents.append(text)
        metadatas.append(metadata)
        ids.append(chunk_id)

    return documents, metadatas, ids


def add_documents(chunks, embeddings):
    """
    原有入库接口，保留兼容性。
    """

    if not chunks:
        print("没有可写入的文本片段")
        return

    documents, metadatas, ids = _build_records(
        chunks,
        embeddings
    )

    collection.upsert(
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )

    print(f"本次写入或更新 {len(ids)} 个文本片段")


def document_exists(filename):
    """检查指定 PDF 是否已经存在于知识库中。"""

    result = collection.get(
        where={"source": filename},
        limit=1
    )

    return len(result["ids"]) > 0


def get_document_hash(filename):
    """获取指定 PDF 当前保存的 SHA256 指纹。"""

    result = collection.get(
        where={"source": filename},
        limit=1,
        include=["metadatas"]
    )

    if not result["ids"]:
        return None

    metadata = result["metadatas"][0] or {}

    return metadata.get("file_hash")


def replace_document(chunks, embeddings, filename, file_hash):
    """
    更新指定 PDF 的全部 Chunk。

    先保存旧数据快照，再写入新数据。
    新数据写入失败或旧数据清理失败时，尝试恢复旧数据。
    """

    if not chunks:
        raise ValueError(
            f"{filename} 没有有效 Chunk，拒绝替换旧数据"
        )

    if len(chunks) != len(embeddings):
        raise ValueError(
            "chunks 数量必须与 embeddings 数量一致"
        )

    # 确保所有 Chunk 都属于当前 PDF
    for chunk in chunks:
        source = chunk.get("metadata", {}).get("source")

        if source != filename:
            raise ValueError(
                f"Chunk 来源不匹配：期望 {filename}，实际 {source}"
            )

    # 获取旧数据快照
    old_data = collection.get(
        where={"source": filename},
        include=[
            "documents",
            "metadatas",
            "embeddings"
        ]
    )

    old_ids = old_data["ids"]

    # 整理新数据
    documents, metadatas, new_ids = _build_records(
        chunks,
        embeddings,
        file_hash=file_hash
    )

    try:
        # 第一步：先写入新 Chunk
        collection.upsert(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=new_ids
        )

        # 第二步：清理旧版本中不再需要的 Chunk
        new_id_set = set(new_ids)

        obsolete_ids = [
            old_id
            for old_id in old_ids
            if old_id not in new_id_set
        ]

        if obsolete_ids:
            collection.delete(
                ids=obsolete_ids
            )

        print(
            f"PDF 更新成功：{filename}，"
            f"共保存 {len(new_ids)} 个文本片段，"
            f"清理 {len(obsolete_ids)} 个旧片段"
        )

    except Exception:
        print(f"PDF 更新失败，尝试恢复旧数据：{filename}")

        try:
            # 先恢复原有 Chunk
            if old_ids:
                collection.upsert(
                    documents=old_data["documents"],
                    embeddings=old_data["embeddings"].tolist(),
                    metadatas=old_data["metadatas"],
                    ids=old_ids
                )

            # 再清理本次新增的 Chunk
            old_id_set = set(old_ids)

            rollback_ids = [
                new_id
                for new_id in new_ids
                if new_id not in old_id_set
            ]

            if rollback_ids:
                collection.delete(
                    ids=rollback_ids
                )

            print(f"旧数据恢复完成：{filename}")

        except Exception as rollback_error:
            print(f"警告：旧数据恢复失败：{rollback_error}")

        raise


def delete_document(filename):
    """删除指定 PDF 对应的全部 Chunk。"""

    collection.delete(
        where={"source": filename}
    )

    print(f"已从知识库删除：{filename}")


def delete_missing_documents(active_files):
    """
    删除知识库中存在、但当前 data 目录中已经不存在的 PDF。

    active_files：当前 data 目录中的 PDF 文件名集合或列表。
    """

    active_files = set(active_files)

    result = collection.get(
        include=["metadatas"]
    )

    existing_sources = {
        metadata.get("source")
        for metadata in result["metadatas"]
        if metadata and metadata.get("source")
    }

    missing_sources = existing_sources - active_files

    for filename in sorted(missing_sources):
        delete_document(filename)

    return sorted(missing_sources)
