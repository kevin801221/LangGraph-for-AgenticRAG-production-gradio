import config
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

class VectorDbManager:
    """
    向量資料庫管理員。
    負責連接 Qdrant 資料庫，並處理知識庫的初始化與檢索設定。
    """
    __client: QdrantClient
    __dense_embeddings: HuggingFaceEmbeddings # 稠密嵌入：用於語意搜尋 (意義相近的)
    __sparse_embeddings: FastEmbedSparse    # 稀疏嵌入：用於關鍵字搜尋 (字面上匹配的)

    def __init__(self):
        # 初始化 Qdrant 客戶端，使用在地路徑存儲資料
        self.__client = QdrantClient(path=config.QDRANT_DB_PATH)
        # 載入指定的 Embedding 模型
        self.__dense_embeddings = HuggingFaceEmbeddings(model_name=config.DENSE_MODEL)
        self.__sparse_embeddings = FastEmbedSparse(model_name=config.SPARSE_MODEL)

    def create_collection(self, collection_name):
        """
        建立一個 Collection (類似資料庫的資料表)。
        """
        if not self.__client.collection_exists(collection_name):
            print(f"Creating collection: {collection_name}...")
            self.__client.create_collection(
                collection_name=collection_name,
                # 設定向量配置：使用 Cosine 相似度演算法
                vectors_config=qmodels.VectorParams(
                    size=len(self.__dense_embeddings.embed_query("test")), 
                    distance=qmodels.Distance.COSINE
                ),
                # 啟用稀疏向量支援 (為了之後的 Hybrid Search)
                sparse_vectors_config={config.SPARSE_VECTOR_NAME: qmodels.SparseVectorParams()},
            )
            print(f"✓ Collection created: {collection_name}")
        else:
            print(f"✓ Collection already exists: {collection_name}")

    def delete_collection(self, collection_name):
        """
        刪除指定的 Collection (清空知識庫)。
        """
        try:
            if self.__client.collection_exists(collection_name):
                print(f"Removing existing Qdrant collection: {collection_name}")
                self.__client.delete_collection(collection_name)
        except Exception as e:
            print(f"Warning: could not delete collection {collection_name}: {e}")

    def get_collection(self, collection_name) -> QdrantVectorStore:
        """
        獲取向量資料庫的連線對象。
        這裡啟用了 HYBRID 檢索模式 (語意 + 關鍵字)。
        """
        try:
            return QdrantVectorStore(
                    client=self.__client,
                    collection_name=collection_name,
                    embedding=self.__dense_embeddings,
                    sparse_embedding=self.__sparse_embeddings,
                    retrieval_mode=RetrievalMode.HYBRID, # 混合搜尋模式！
                    sparse_vector_name=config.SPARSE_VECTOR_NAME
                )
        except Exception as e:
            print(f"Unable to get collection {collection_name}: {e}")