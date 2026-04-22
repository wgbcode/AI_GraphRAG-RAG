import base64
import hashlib
import io
import os
import re
from typing import List, Dict

from PIL import Image
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import MarkdownHeaderTextSplitter
from milvus_db.db_operator import do_save_to_milvus
from my_llm import embedding
from utils.common_utils import get_sorted_md_files
from utils.log_utils import log


class MarkdownDirSplitter:

    def __init__(self, images_output_dir: str, text_chunk_size: int = 1000):
        """

        :param images_output_dir:  md中的图片，存放的目录
        :param text_chunk_size:
        """
        self.images_output_dir = images_output_dir
        self.text_chunk_size = text_chunk_size
        os.makedirs(self.images_output_dir, exist_ok=True)

        # 标题层级配置
        self.headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        self.text_splitter = MarkdownHeaderTextSplitter(self.headers_to_split_on)

        # 语义分割器
        # self.embedding = CustomQwen3Embeddings("Qwen/Qwen3-Embedding-0.6B")
        """
        语义分割器的逻辑
        1、按正则对文本进行分割，主要是句号、问号、感叹号、空格。默认是英文格式 (?<=[.?!])\s+，
        可设置为中文格式。sentence_split_regex=r'(?<=[。？！\n])'
        2、构建每个句子的上下文缓冲窗口，让语义的判断更完整。例如，当 buffer_size=2 时，
        会组合 [i-2, i-1, i, i+1, i+2] 五个句子，它们之间形成一个语义单元
        3、使用传入的向量模型向量化每一个句子
        4、通过余弦距离计算每两个句子间的语义相关性
        5、根据断点阈值判定进行文本切割。breakpoint_threshold_type="percentile"；
        breakpoint_threshold_amount=85
        （1）百分位法（通用场景，鲁棒性最强）：先对句子间的语义相关性进行排序，然后在断点阈值处进行切割（如设置成 85%，
        那么前 15% 就是断点阈值）
        （2）标准差法（文本语义波动大的场景，只分割差异极大的部分）：阈值 = 距离均值 + X 倍标准差，超过则分割
        （3）四分位法（数据存在极端离群值的场景）：基于四分位距计算异常值阈值，阈值 = Q3 + X*IQR，超过则分割
        （4）梯度法（语义过渡平滑的长文本，如小说、技术文档）：基于距离的梯度变化率判定，当距离的增长梯度出现突变时分割
        6、分块合并与约束。切割后，如果存在过小的 chunker，小分块会自动合并到大分块。min_chunk_size=50 
        """
        self.semantic_splitter = SemanticChunker(
            embedding, breakpoint_threshold_type="percentile"
        )

    def save_base64_to_image(self, base64_str: str, output_path: str) -> None:
        """将base64字符串解码为图像并保存"""
        if base64_str.startswith("data:image"):
            base64_str = base64_str.split(",", 1)[1]

        img_data = base64.b64decode(base64_str)
        img = Image.open(io.BytesIO(img_data))
        img.save(output_path)

    def process_images(self, content: str, source: str) -> List[Document]:
        """处理Markdown中的base64图片"""
        image_docs = []
        pattern = r'data:image/(.*?);base64,(.*?)\)'  # 正则匹配base64图片

        def replace_image(match):
            img_type = match.group(1).split(';')[0]
            base64_data = match.group(2)

            # 生成唯一文件名
            hash_key = hashlib.md5(base64_data.encode()).hexdigest()
            filename = f"{hash_key}.{img_type if img_type in ['png', 'jpg', 'jpeg'] else 'png'}"
            img_path = os.path.join(self.images_output_dir, filename)

            # 保存图片
            self.save_base64_to_image(base64_data, img_path)

            # 创建图片Document
            image_docs.append(Document(
                page_content=str(img_path),
                metadata={
                    "source": source,
                    "alt_text": "图片",
                    "embedding_type": "image"
                }
            ))

            return "[图片]"

        # 替换所有base64图片
        content = re.sub(pattern, replace_image, content, flags=re.DOTALL)
        return image_docs


    def process_md_file(self, md_file: str) -> List[Document]:
        """
        单独处理一个md文件
        :param md_file:
        :return:
        """
        with open(md_file, "r", encoding="utf-8") as file:
            content = file.read()

        # 分割Markdown内容
        split_documents: List[Document] = self.text_splitter.split_text(content)
        """
        1、保存移除图片后每一个 doc 以及生成的 image_docs，它们都是 Document 对象
        2、image_docs 中每一个 Document 对象的字段组成
        （1）page_content：base64 图片会转换成本地文件，这里保存转换后的文件路径
        （2）metadata：标注 document 是图片类型（embedding_type），并保存 md 文档的源路径（source），方便后继做关联
        """
        documents = []
        for doc in split_documents:
            # 处理图片
            if '![](data:image/png;base64' in doc.page_content:
                image_docs: Document = self.process_images(doc.page_content, md_file)
                # 移除图片之后，还有剩下的文本内容
                cleaned_content = self.remove_base64_images(doc.page_content)
                if cleaned_content.strip():
                    doc.metadata['embedding_type'] = 'text'
                    # 先保存移除图片后的文档
                    documents.append(Document(page_content=cleaned_content, metadata=doc.metadata))
                # 再保存生成图片的文档
                documents.extend(image_docs)

            else:
                doc.metadata['embedding_type'] = 'text'
                documents.append(doc)

        # 语义分割
        final_docs = []
        for d in documents:
            # 图片的 page_content 肯定不会大于 text_chunk_size，所以只会对文本语义切割
            if len(d.page_content) > self.text_chunk_size:
                final_docs.extend(self.semantic_splitter.split_documents([d]))
            else:
                final_docs.append(d)

        return final_docs

    def remove_base64_images(self, text: str) -> str:
        """移除所有Base64图片标记"""
        pattern = r'!\[\]\(data:image/(.*?);base64,(.*?)\)'
        return re.sub(pattern, '', text)


    """
    最终结果示例。目的是添加 Header 1、Header 2、Header 3，如果没有，则置为空
    
    Document(
      page_content="低延迟、高吞吐",
      metadata={
        "Header 1": "第一章 Apache Flink 概述",
        "Header 2": "1.1 简介",
        "Header 3": "1.1.1 核心特性",
        "source": "chapter1.pdf",
        "embedding_type": "text"
      }
    )
    """
    def add_title_hierarchy(self, documents: List[Document], source_filename: str) -> List[Document]:
        """为文档添加标题层级结构"""
        current_titles = {1: "", 2: "", 3: ""}
        processed_docs = []

        for doc in documents:
            new_metadata = doc.metadata.copy()
            new_metadata['source'] = source_filename

            # 更新标题状态
            for level in range(1, 4):
                header_key = f'Header {level}'
                # 上面有定义
                # self.headers_to_split_on = [
                #     ("#", "Header 1"),
                #     ("##", "Header 2"),
                #     ("###", "Header 3"),
                # ]
                if header_key in new_metadata:
                    current_titles[level] = new_metadata[header_key]
                    for lower_level in range(level + 1, 4):
                        current_titles[lower_level] = ""

            # 补充缺失的标题
            for level in range(1, 4):
                header_key = f'Header {level}'
                if header_key not in new_metadata:
                    new_metadata[header_key] = current_titles[level]
                elif current_titles[level] != new_metadata[header_key]:
                    new_metadata[header_key] = current_titles[level]

            processed_docs.append(
                Document(
                    page_content=doc.page_content,
                    metadata=new_metadata
                )
            )

        return processed_docs

    def process_md_dir(self, md_dir: str, source_filename: str) -> List[Document]:
        """
        指定一个md文件目录，切割里面的所有数据
        :param md_dir:
        :param source_filename:  md数据的原始文件（pdf）。
        :return:
        """
        # 按照页号，把所有的md文件排序
        md_files = get_sorted_md_files(md_dir)
        all_documents = []
        for md_file in md_files:
            log.info(f"真正处理的文件为： {md_file}")
            # 开始处理每一个 md 文件
            all_documents.extend(self.process_md_file(md_file))
        # 处理完后，再添加标题层级
        return self.add_title_hierarchy(all_documents, source_filename)


if __name__ == '__main__':
    md_dir = r'E:\my_project\Multimodal_RAG\output\第一章 Apache Flink 概述'

    splitter = MarkdownDirSplitter(images_output_dir=r'E:\my_project\Multimodal_RAG\output\images')
    docs = splitter.process_md_dir(md_dir, source_filename='第一章 Apache Flink 概述.pdf')

    res: List[Dict] = do_save_to_milvus(docs)
    # 打印结果
    for i, doc in enumerate(res):
        print(f"\n文档 #{i + 1}:")
        print(doc['text'], doc['image_path'])
        # print(f"内容: {doc.page_content[:30]}...")
        # print(f"元数据: {doc.metadata}...")

        # print(f"一级标题: {doc.metadata.get('Header 1', '')}")
        # print(f"二级标题: {doc.metadata.get('Header 2', '')}")
        # print(f"三级标题: {doc.metadata.get('Header 3', '')}")
        #
        # texts = [
        #     "Lambda架构中针对实时数据处理我们可以使用Spark计算框架进行分析,Spark针对实时数据进行分析本质是将实时流数据看成微批进行处理。",
        #     "基于有状态计算的方式最大的优势是不需要将原始数据重新从外部存储中拿出来,从而进行全量计算,因为这种计算方式的代价可能是非常高的。",
        # ]
        #
        # # 假设的图像数据路径列表（本地路径）
        # images = [
        #     "/root/autodl-tmp/code/PythonProject18/output/第一章 Apache Flink 概述/48deddd5ed7d0927ff5de3fa3ab7e635.png",
        #     "/root/autodl-tmp/code/PythonProject18/output/第一章 Apache Flink 概述/52854c9de195f06b255e93ca363b15db.png",
        # ]
        #
        # e_fused = gme_st.encode({'text': '文本的内容，最好是图片的标题，和描述以及图例', 'image': '图片的路径'}),