from typing import List
from langchain_core.tools import tool
from db.parent_store_manager import ParentStoreManager

class ToolFactory:
    """
    工具工廠。
    負責產出讓 AI 可以調用的「外掛功能」，例如搜尋資料庫。
    """
    def __init__(self, collection):
        self.collection = collection
        self.parent_store_manager = ParentStoreManager()
    
    def _search_child_chunks(self, query: str, k: int) -> List[dict]:
        """
        搜尋最相關的子文本塊。
        這裡使用了 similarity_search 並設定了門檻值 (score_threshold)。
        """
        try:
            results = self.collection.similarity_search(query, k=k, score_threshold=0.7)
            return [
                {
                    "content": doc.page_content,
                    "parent_id": doc.metadata.get("parent_id", ""),
                    "source": doc.metadata.get("source", "")
                }
                for doc in results
            ]
        except Exception as e:
            print(f"搜尋子塊出錯: {e}")
            return []
    
    def _retrieve_parent_chunks(self, parent_ids: List[str]) -> List[dict]:
        """
        根據 ID 獲取完整的父文本上下文。
        """
        return self.parent_store_manager.load_many(parent_ids)
    
    def create_tools(self) -> List:
        """建立並回傳 LangChain 工具清單。"""
        search_tool = tool("search_child_chunks")(self._search_child_chunks)
        retrieve_tool = tool("retrieve_parent_chunks")(self._retrieve_parent_chunks)
        
        return [search_tool, retrieve_tool]