import json
import shutil
import config
from pathlib import Path
from typing import List, Dict

class ParentStoreManager:
    """
    父文本塊商店管理員。
    負責在本地磁碟存儲完整的文本塊內容。
    當向量搜尋找到過小的「子塊」後，我們會根據 ID 回來這裡抓取完整的「父塊」上下文。
    """
    __store_path: Path

    def __init__(self, store_path=config.PARENT_STORE_PATH):
        self.__store_path = Path(store_path) 
        self.__store_path.mkdir(parents=True, exist_ok=True)

    def save(self, parent_id: str, content: str, metadata: Dict) -> None:
        """儲存單一父塊到 JSON 檔案。"""
        file_path = self.__store_path / f"{parent_id}.json"
        file_path.write_text(
            json.dumps({"page_content": content,"metadata": metadata}, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
    
    def save_many(self, parents: List) -> None:
        """批量儲存多個父塊。"""
        for parent_id, doc in parents:
            self.save(parent_id, doc.page_content, doc.metadata)

    def load(self, parent_id: str) -> Dict:
        """根據 ID 載入父塊內容。"""
        file_path = self.__store_path / (
            parent_id if parent_id.lower().endswith(".json") else f"{parent_id}.json"
        )
        return json.loads(file_path.read_text(encoding="utf-8"))
    
    def load_many(self, parent_ids: List[str]) -> List[Dict]:
        """批量載入多個父塊。"""
        unique_ids = sorted(set(parent_ids))
        results = []
        
        for parent_id in unique_ids:
            data = self.load(parent_id)
            results.append({
                "content": data["page_content"],
                "parent_id": parent_id,
                "metadata": data["metadata"]
            })
        return results
    
    def clear_store(self) -> None:
        """清空儲存目錄。"""
        if self.__store_path.exists():
            shutil.rmtree(self.__store_path)
        self.__store_path.mkdir(parents=True, exist_ok=True)