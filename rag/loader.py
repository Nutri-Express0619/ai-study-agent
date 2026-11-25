
from pypdf import PdfReader
import os


def load_document(path):
    """
    加载 PDF，并提取每一页的文本和元数据。
    """

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"PDF 文件不存在：{path}"
        )

    reader = PdfReader(path)

    if reader.is_encrypted:
        raise ValueError(
            f"PDF 已加密，无法直接读取：{path}"
        )

    pages = []

    for page_number, page in enumerate(reader.pages):

        text = page.extract_text() or ""

        pages.append(
            {
                "text": text,
                "metadata": {
                    "source": os.path.basename(path),
                    "page": page_number + 1
                }
            }
        )

    return pages
