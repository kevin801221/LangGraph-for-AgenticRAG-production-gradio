# --- 目錄配置 (Directory Configuration) ---
MARKDOWN_DIR = "markdown_docs"   # 存放 PDF 轉換後的 Markdown 檔案目錄
PARENT_STORE_PATH = "parent_store" # 存放父文本塊 (JSON) 的目錄
QDRANT_DB_PATH = "qdrant_db"      # Qdrant 向量資料庫的儲存路徑

# --- Qdrant 配置 ---
CHILD_COLLECTION = "document_child_chunks" # 子塊的 Collection 名稱
SPARSE_VECTOR_NAME = "sparse"              # 稀疏向量的名稱 (用於 Hybrid Search)

# --- 模型配置 (Model Configuration) ---
DENSE_MODEL = "sentence-transformers/all-mpnet-base-v2" # 語意搜尋用的 Embedding 模型
SPARSE_MODEL = "Qdrant/bm25"                             # 關鍵字搜尋用的模型
LLM_MODEL = "qwen3:4b-instruct-2507-q4_K_M"              # 大語言模型名稱
LLM_TEMPERATURE = 0                                      # 生成溫度 (0 代表最穩定)

# --- 文本切分配置 (Text Splitter Configuration) ---
CHILD_CHUNK_SIZE = 500      # 子塊的大小 (字數)
CHILD_CHUNK_OVERLAP = 100   # 子塊之間的重疊區塊
MIN_PARENT_SIZE = 2000      # 父塊的最小大小
MAX_PARENT_SIZE = 10000     # 父塊的最大大小
HEADERS_TO_SPLIT_ON = [     # 指定哪些 Markdown 標題要作為切分基準
    ("#", "H1"),
    ("##", "H2"),
    ("###", "H3")
]
