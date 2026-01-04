from typing import List
from pydantic import BaseModel, Field

class QueryAnalysis(BaseModel):
    """
    問題分析架構。
    用於讓 LLM 回傳標註後的 JSON，判斷問題是否清楚。
    """
    is_clear: bool = Field(
        description="表示使用者的問題是否清楚且可回答。"
    )
    questions: List[str] = Field(
        description="重寫後、自包含的子問題清單。"
    )
    clarification_needed: str = Field(
        description="如果問題不清楚，向使用者要求的澄清說明。"
    )