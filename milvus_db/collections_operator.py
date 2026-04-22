from pymilvus import MilvusClient, DataType, Function, FunctionType


COLLECTION_NAME = 't_doc_collection'

# 长期历史记录存储的集合名称
CONTEXT_COLLECTION_NAME = 't_context_collection'

client = MilvusClient(
    uri="http://159.75.34.213:19530",
    user="root",
    password="Milvus",
    # db_name="default",
)


# 创建多模态 RAG 向量数据库集合，支持图文混合检索
# 查询场景："找架构图"、"找 Flink 介绍"
def create_db_collection():

    # 创建表结构
    schema = client.create_schema()
    # 主键。自动生成，64位整数
    schema.add_field(field_name='id', datatype=DataType.INT64, is_primary=True, auto_id=True)
    # 文本内容/图片描述。VARCHAR：可变长度字符串。最大长度 6000 字符。启用文本分割器。使用 jieba 分词器处理中文。只保留中文和字母数字
    schema.add_field(field_name='text', datatype=DataType.VARCHAR, max_length=6000, enable_analyzer=True,
                     analyzer_params={"tokenizer": "jieba", "filter": ["cnalphanumonly"]})
    # 文档类型。text、images、null
    schema.add_field(field_name='category', datatype=DataType.VARCHAR, max_length=1000, nullable=True)
    # 源文件名
    schema.add_field(field_name='filename', datatype=DataType.VARCHAR, max_length=1000, nullable=True)
    # 文件扩展名。.md、.pdf、null
    schema.add_field(field_name='filetype', datatype=DataType.VARCHAR, max_length=1000, nullable=True)
    # 图片路径
    schema.add_field(field_name='image_path', datatype=DataType.VARCHAR, max_length=1000, nullable=True)
    # 标题层级拼接。如 “第一章 -> 2.1 简介”
    schema.add_field(field_name='title', datatype=DataType.VARCHAR, max_length=1000, nullable=True)
    # SPARSE_FLOAT_VECTOR：稀疏向量，由 BM25 函数自动生成，用于关键词检索
    schema.add_field(field_name='sparse', datatype=DataType.SPARSE_FLOAT_VECTOR)
    # FLOAT_VECTOR：：稠密向量，1024 维，存储 Qwen3 嵌入模型的输出，用于语义检索
    schema.add_field(field_name='dense', datatype=DataType.FLOAT_VECTOR, dim=1024)

    # 添加 BM25 函数
    # 定义自动处理函数：从 text 字段提取关键词，生成 BM25 稀疏向量存入 sparse 字
    # 无需手动计算稀疏向量，插入文本时自动生成
    bm25_function = Function(
        name="text_bm25_emb",
        input_field_names=["text"],
        output_field_names=["sparse"],
        function_type=FunctionType.BM25,
    )
    schema.add_function(bm25_function)

    # 配置索引参数
    index_params = client.prepare_index_params()
    # 索引参数添加稀疏向量索引
    # sparse 字段使用倒排索引，支持 BM25 相似度计算
    index_params.add_index(
        field_name="sparse",
        index_name="sparse_inverted_index",
        index_type="SPARSE_INVERTED_INDEX",  # Inverted index type for sparse vectors
        metric_type="BM25",  # 倒排索引
        params={
            "inverted_index_algo": "DAAT_MAXSCORE", # 高效遍历非零词的算法
            "bm25_k1": 1.2,  # 1.2 ~ 2.0 (1.2) 词频 (TF) 的饱和度: 高频词的贡献越大，词频影响越线性，饱和度增长越慢(通俗：控制一个词出现多少次才算“多”)
            "bm25_b": 0.75  # 0.0 ~ 1.0 (0.75) 文档长度归一化的强度： 文档长度的影响越大，对长文档的惩罚越强（通俗：控制“长篇大论”相对于“言简意赅”的劣势有多大，旨在避免长文档仅仅因为包含更多词汇而在相似度计算中占据不公平的优势。）
        },
    )
    # 索引参数添加稠密向量索引
    # dense 字段使用自动索引（Milvus 根据数据量选择最优结构）
    index_params.add_index(
        field_name="dense",
        index_name="dense_inverted_index",
        index_type="AUTOINDEX",
        metric_type="IP" # 内积相似度，适合归一化后的嵌入向量
    )

    # 创建集合
    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        index_params=index_params
    )


# 创建聊天记录存储集合，支持多模态对话历史的混合检索
# 查询场景："我昨天问了什么"、"查找用户 A 的发言"
def create_store_collection():

    schema = client.create_schema()
    schema.add_field(field_name='id', datatype=DataType.INT64, is_primary=True, auto_id=True)
    # 某一条聊天记录的文本内容
    schema.add_field(field_name='context_text', datatype=DataType.VARCHAR, max_length=6000, enable_analyzer=True,
                     analyzer_params={"tokenizer": "jieba", "filter": ["cnalphanumonly"]})
    # 用户名
    schema.add_field(field_name='user', datatype=DataType.VARCHAR, max_length=1000, nullable=True)
    # 时间戳，记录聊天时间
    schema.add_field(field_name='timestamp', datatype=DataType.INT64, nullable=True)
    # 消息类型（如"text" / "image" / "file"），可空
    schema.add_field(field_name='message_type', datatype=DataType.VARCHAR, max_length=100, nullable=True)
    schema.add_field(field_name='context_sparse', datatype=DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field(field_name='context_dense', datatype=DataType.FLOAT_VECTOR, dim=1024)

    bm25_function = Function(
        name="text_bm25_emb",  # Function name
        input_field_names=["context_text"],  # Name of the VARCHAR field containing raw text data
        output_field_names=["context_sparse"],
        function_type=FunctionType.BM25,  # Set to `BM25`
    )
    schema.add_function(bm25_function)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="context_sparse",
        index_name="context_sparse_inverted_index",
        index_type="SPARSE_INVERTED_INDEX",  # Inverted index type for sparse vectors
        metric_type="BM25",
        params={
            "inverted_index_algo": "DAAT_MAXSCORE",
            "bm25_k1": 1.2,  # 1.2 ~ 2.0 (1.2) 词频 (TF) 的饱和度: 高频词的贡献越大，词频影响越线性，饱和度增长越慢(通俗：控制一个词出现多少次才算“多”)
            "bm25_b": 0.75  # 0.0 ~ 1.0 (0.75) 文档长度归一化的强度： 文档长度的影响越大，对长文档的惩罚越强（通俗：控制“长篇大论”相对于“言简意赅”的劣势有多大，旨在避免长文档仅仅因为包含更多词汇而在相似度计算中占据不公平的优势。）
        },
    )
    index_params.add_index(
        field_name="context_dense",
        index_name="context_dense_inverted_index",
        index_type="AUTOINDEX",
        metric_type="IP"
    )

    client.create_collection(
        collection_name=CONTEXT_COLLECTION_NAME,
        schema=schema,
        index_params=index_params
    )

if __name__ == '__main__':
    # create_db_collection()
    create_store_collection()
    # 查看集合信息
    res = client.describe_collection(
        collection_name=COLLECTION_NAME
    )

    print(res)