
import os
import hashlib

from .loader import load_document
from .splitter import split_text
from .embedding import get_embedding
from .vectorstore import (
    get_document_hash,
    replace_document,
    delete_missing_documents
)


# PDF 存放目录
data_dir = os.getenv("RAG_DATA_DIR", "./data")

# 是否自动删除磁盘中已经不存在的 PDF
# 默认关闭，避免误删知识库资料
SYNC_DELETE_MISSING_PDFS = (
    os.getenv(
        "RAG_SYNC_DELETE_MISSING_PDFS",
        "false"
    ).lower() == "true"
)


def calculate_file_hash(path):
    """计算文件的 SHA256 指纹。"""

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


def ingest_pdfs():

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"PDF 目录不存在：{os.path.abspath(data_dir)}"
        )

    # 只处理 PDF，并按文件名排序
    pdf_files = sorted(
        filename
        for filename in os.listdir(data_dir)
        if filename.lower().endswith(".pdf")
        and os.path.isfile(os.path.join(data_dir, filename))
    )

    if not pdf_files:
        print(f"目录中没有 PDF 文件：{os.path.abspath(data_dir)}")

    for filename in pdf_files:

        print(f"\n开始检查：{filename}")

        pdf_path = os.path.join(data_dir, filename)

        try:
            # 1. 计算当前 PDF 指纹
            current_hash = calculate_file_hash(pdf_path)

            # 2. 查询数据库中已保存的指纹
            stored_hash = get_document_hash(filename)

            # 3. 文件没有变化，跳过
            if stored_hash == current_hash:
                print(f"文件没有变化，跳过：{filename}")
                continue

            if stored_hash is None:
                print(f"发现新 PDF，准备入库：{filename}")
            else:
                print(f"发现 PDF 内容变化，准备更新：{filename}")

            # 4. 加载 PDF
            documents = load_document(pdf_path)

            # 5. 切分文本
            chunks = split_text(documents)

            if not chunks:
                print(
                    f"没有提取到有效文本，保留原有数据：{filename}"
                )
                continue

            # 6. 生成全部 Embedding
            embeddings = []

            for index, chunk in enumerate(chunks, start=1):
                vector = get_embedding(chunk["text"])

                if vector is None:
                    raise ValueError(
                        f"第 {index} 个 Chunk 的 Embedding 为空"
                    )

                embeddings.append(vector)

            # 7. 更新数据库
            # 只有新数据全部准备完成后，才进入替换流程
            replace_document(
                chunks=chunks,
                embeddings=embeddings,
                filename=filename,
                file_hash=current_hash
            )

            print(
                f"文件处理完成：{filename}，"
                f"共生成 {len(chunks)} 个文本片段"
            )

        except Exception as exc:
            print(f"处理失败：{filename}")
            print(f"错误信息：{exc}")

            # 失败时停止本轮入库，避免继续执行目录删除同步
            raise

    # 8. 可选：同步清理已经从 data 目录删除的 PDF
    if SYNC_DELETE_MISSING_PDFS:

        print("\n开始检查知识库中的失效 PDF")

        deleted_files = delete_missing_documents(
            pdf_files
        )

        if deleted_files:
            print(
                f"已清理 {len(deleted_files)} 个失效 PDF："
            )

            for filename in deleted_files:
                print(f"- {filename}")
        else:
            print("没有需要清理的 PDF")

    else:
        print(
            "\n自动删除同步已关闭，"
            "不会删除知识库中已有但目录中不存在的 PDF"
        )

    print("\n知识库入库流程结束")


if __name__ == "__main__":
    ingest_pdfs()
