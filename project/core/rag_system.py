import uuid
from langchain_ollama import ChatOllama
import config
from db.vector_db_manager import VectorDbManager
from db.parent_store_manager import ParentStoreManager
from document_chunker import DocumentChuncker
from rag_agent.tools import ToolFactory
from rag_agent.graph import create_agent_graph

class RAGSystem:
    """
    RAG 系統的最高層級封裝。
    它整合了資料庫、切分器與 LangGraph Agent，是系統的指揮中心。
    """
    def __init__(self, collection_name=config.CHILD_COLLECTION):
        self.collection_name = collection_name
        self.vector_db = VectorDbManager()
        self.parent_store = ParentStoreManager()
        self.chunker = DocumentChuncker()
        self.agent_graph = None
        # 為每段對話產生一個唯一的 ID，用於記憶管理
        self.thread_id = str(uuid.uuid4())
        
    def initialize(self):
        """
        系統初始化：建立資料庫、載入 LLM 並編譯思考圖 (Graph)。
        """
        self.vector_db.create_collection(self.collection_name)
        collection = self.vector_db.get_collection(self.collection_name)
        
        # 載入大語言模型
        llm = ChatOllama(model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE)
        # 準備 AI 可以使用的工具 (例如：從向量資料庫搜尋)
        tools = ToolFactory(collection).create_tools()
        # 編譯 LangGraph 決策圖
        self.agent_graph = create_agent_graph(llm, tools)
        
    def get_config(self):
        """
        獲取目前對話的配置，主要用於區分不同使用者的記憶。
        """
        return {"configurable": {"thread_id": self.thread_id}}
    
    def reset_thread(self):
        """
        重置對話記憶 (清除歷史記錄)。
        """
        try:
            self.agent_graph.checkpointer.delete_thread(self.thread_id)
        except Exception as e:
            print(f"Warning: Could not delete thread {self.thread_id}: {e}")
        self.thread_id = str(uuid.uuid4())