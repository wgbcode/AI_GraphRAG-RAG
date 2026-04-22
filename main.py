import os
from typing import Dict, List

import gradio as gr

from dots_ocr.parser import do_parse
from milvus_db.db_operator import do_save_to_milvus
from splitters.splitter_md import MarkdownDirSplitter
from utils.common_utils import delete_directory_if_non_empty, get_filename, get_sorted_md_files
from utils.log_utils import log

# md存储的临时模型
base_md_dir = r'E:\my_project\Multimodal_RAG\output'


class ProcessorAPP:

    def __init__(self):
        self.pdf_path = None
        self.md_dir = None
        self.md_files = None
        self.file_contents = {}

    def upload_pdf(self, pdf_file):
        """处理PDF的文件上传"""
        log.info(f"上传pdf文件：{pdf_file}")
        self.pdf_path = pdf_file if pdf_file else None
        if self.pdf_path:
            return [
                f"PDF已上传: {os.path.basename(self.pdf_path)}",  # status
                gr.Button(interactive=True)
            ]
        else:
            return [
                "上传文件没有成功，请重新上传PDF文件",  # status
                gr.Button(interactive=False)
            ]

    def parse_pdf(self):
        """解析pdf文件，变成多个md文件"""
        md_files_dir = os.path.join(base_md_dir, get_filename(self.pdf_path, False))
        delete_directory_if_non_empty(md_files_dir)
        """
        概念理解：
        1、OCR：光学字符识别
        2、核心能力：是识别「像素图像中的文字」，它本身不能直接解析非图像的二进制 / 结构化文件。除了常规图片、PDF 之外，
        所有能「渲染 / 提取成图像」的文件，都可以通过「先转图像→再 OCR 识别」的流程完成解析，这是所有扩展格式的底层逻辑
        
        总结：
        1、封装了使用 dots.orc 来解析图片和 pdf 的逻辑
        2、解析图片时，需要统一分辨率（DPI=200），因为 dots.ocr 在训练时就是根据 DPI=200 进行训练的
        3、解析完成后，每个 chunker 输出的文件包括 图片（带 bbox 标注）、json 文件、md 文件
        4、pdf 的解析逻辑，是先将 pdf 文件转换成多张图片，然后再循环按照单张图片的逻辑进行解析
        
        问题：
        1、如何解析 word、PPT？和解析 PDF 一样，都要先将文件先转换成图像，再解析
        2、如何解析可编辑的 excel？直接用 Python 专用的 Excel 处理库即可，不需要 OCR。如果是 excel 扫描件，可以用 ocr
        """
        do_parse(input_path=self.pdf_path, num_thread=32, no_fitz_preprocess=True)
        if os.path.isdir(md_files_dir):
            self.md_dir = md_files_dir
            log.info(f"PDF已解析，生成了{len(os.listdir(md_files_dir))}个md文件")
            self.md_files = get_sorted_md_files(self.md_dir)
            log.info(f"PDF已解析，生成的MD文件列表：{self.md_files}")
            # 把第一个文件的内容展示出来
            # 读取所有的md文件内容
            for f in self.md_files:
                try:
                    with open(f, 'r', encoding='utf-8') as file:
                        self.file_contents[f] = file.read()
                except Exception as e:
                    print(f"读取文件 {f} 时出错: {e}")
                    self.file_contents[f] = f"读取文件内容时出错: {e}"
            file_names = [os.path.basename(f) for f in self.md_files]
            return [
                f"解析完成，共 {len(self.md_files)} 个MD文件",  # status
                gr.Dropdown(choices=file_names, label="MD文件列表", interactive=True),  # file_dropdown
                gr.Button(interactive=False),  # parse_btn
                gr.update(interactive=True)  # save_btn - 使用 gr.update
            ]

        else:
            return [
                f"解析失败！",  # status
                gr.Dropdown(interactive=False),  # file_dropdown
                gr.Button(interactive=True),  # parse_btn
                gr.update(interactive=False)  # save_btn - 使用 gr.update
            ]

    def select_md_file(self, selected_file):
        """选择一个md文件，并展示它的内容"""
        log.info(f"选择文件：{selected_file}")
        if selected_file:
            show_file =  None
            for f in self.md_files:
                if os.path.basename(f) == selected_file:
                    show_file = f
                    break
            if show_file and show_file in self.file_contents:
                return self.file_contents[show_file]
            else:
                return "没有找到该文件"
        else:
            return "文件内容加载失败,选择的文件不对"

    def save_to_knowledge(self):
        """存入知识库"""
        if not self.md_dir:
            return "请先解析PDF文件"
        # 初始化文档切割器
        self.splitter = MarkdownDirSplitter(
            images_output_dir=r'E:\my_project\Multimodal_RAG\output\images')
        """
        一、正式开始进行文档切割
        1、使用 MarkdownHeaderTextSplitter，先按标题对文档进行切割
        2、使用 SemanticChunker，当标题内的内容超出阈值时，再按语义对文本进行切割
        3、切割后，返回的都是一个 Document 对象，包含 page-content 和 metadata 两个字段
        4、page-content 存放文本内容或者图片的路径
        5、metadata 注明当前 Document 的类型(text 或 image），源文件路径（pdf），标题的层级关系（Header1、Header2、Header3）
        6、ocr 模型生成的 md 文档中，包含文本和 base64 的图片
        7、base64 的图片，要从原文档移除，并且转换成本地文件保存，page-content 中只保存图片的路径
        8、图片的 metadata 存在问题，只保存了 pdf 的路径，没有 Header1、Header2、Header3，最好进行优化（缺少标题层级关系）
    
        二、最终结果示例
        Document(
          page_content="低延迟、高吞吐...",
          metadata={
            "Header 1": "第一章 Apache Flink 概述",
            "Header 2": "1.1 简介",
            "Header 3": "1.1.1 核心特性",
            "source": "chapter1.pdf",
            "embedding_type": "text"
          }
        )
        
        Document(
            page_content=img_path,
            metadata={
                # 继承原标题层级（建议补充）
                # 不补充也可以，在将图片向量化之前，会根据图片的上下文内容，让大模型生成对每张图片的简短描述
                **original_metadata, 
                "source": source,
                "alt_text": "图片",
                "embedding_type": "image"
            }
        )
        """
        result = self.splitter.process_md_dir(self.md_dir, self.pdf_path)
        """
        一、将数据写入向量知识库
        1、document 对象要先转换成字典
        2、如果 document 对象的类型是图片，要根据相领的文本 document，调用通用大模型，生成图片简短描述，
        保存到字典的 text 中。同时，图片也会由文件重新转换成 base64，方便传给嵌入大模型，进行向量化
        3、大模型向量化后的内容，直接保存到 milvus 向量数据库中
        4、字典示例：
        {
            'text': '第二章 --> 2.1 数据流图 ：如上图所示，数据从左侧流入...',
            'category': 'text',
            'filename': '第二章 系统架构.md',
            'filetype': '.md',
            'image_path': None,
            'title': '第二章 --> 2.1 数据流图'
        }
        
        {
            'text': '',  # 由大模型根据上下文生成简洁摘要，300 字内
            'category': 'image',
            'filename': '第二章 系统架构.md',
            'filetype': '.md',
            'image_path': '/path/to/output/images/a1b2c3d4e5f6789012345678.png',
            'title': ''  # ← 空字符串（因为图片 Document 没有继承 Header 信息）
        }
        
        二、向量知识库
        1、多模态 RAG 集合
        2、聊天记录集合
        
        三、检索
        1、稠密检索。使用嵌入模型对 text 字段向量化，保存到 dense 字段
        2、稀疏检索。使用 BM25 算法基于 text 字段生成，保存到 sparse 字段
        3、添加 index 索引，提高搜索效率
        4、支持多模态 RAG 检索，实现 AnyToAny
        5、支持聊天记录检索，提高检索效率（上下文工程）
        6、支持过滤检索，提高检索效率（基于用户名过滤）
        7、支持混合检索，并引入加权排序算法，提升检索准确性和召回率（WeightedRanker)
        8、支持对检索结果进行评估，如果评估分数小于1.0，则返回空
        9、用户输入后的第一步，是先将问题向量化
        """
        res: List[Dict] = do_save_to_milvus(result)
        # 打印结果
        for i, doc in enumerate(res):
            print(f"\n文档 #{i + 1}:")
            print(doc['text'], doc['image_path'])
        return f"成功存入 {len(res)} 个文档到Milvus"


    def create_interface(self):
        """创建一个构建多模态知识库的界面"""

        with gr.Blocks() as app:
            gr.Markdown("## PDF解析与知识库存储和构建")

            with gr.Row():
                pdf_upload = gr.File(label="上传PDF文件")
                parse_btn = gr.Button("解析PDF", variant="primary", interactive=False)

            status = gr.Textbox(label="状态", value="等待操作...", interactive=False)

            with gr.Row():
                # MD文件列表
                file_dropdown = gr.Dropdown(choices=[], label="MD文件列表", interactive=False)
                # MD文件中的内容
                content = gr.Textbox(label="文件内容", lines=20, interactive=False)

            save_btn = gr.Button("存入知识库", variant="secondary", interactive=False)

            # 绑定按钮点击事件
            pdf_upload.change(
                fn=self.upload_pdf,
                inputs=pdf_upload,
                outputs=[status, parse_btn]
            )

            parse_btn.click(
                fn=self.parse_pdf,
                inputs=[],
                outputs=[status, file_dropdown, parse_btn, save_btn]
            )

            file_dropdown.change(
                fn=self.select_md_file,
                inputs=file_dropdown,
                outputs=content
            )

            save_btn.click(
                fn=self.save_to_knowledge,
                inputs=[],
                outputs=status
            )

        return app


if __name__ == '__main__':
    app = ProcessorAPP()
    interface = app.create_interface()
    interface.launch()
