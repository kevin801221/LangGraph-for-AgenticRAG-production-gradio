from typing import List, Annotated
from langgraph.graph import MessagesState

def accumulate_or_reset(existing: List[dict], new: List[dict]) -> List[dict]:
    if new and any(item.get('__reset__') for item in new):
        return []
    return existing + new

class State(MessagesState):
    """
    主 Agent 圖的狀態。
    記錄了從使用者提問到最終答案的所有中間資訊。
    """
    questionIsClear: bool = False      # 使用者問題是否足夠清楚
    conversation_summary: str = ""    # 過往對話的摘要
    originalQuery: str = ""            # 原始提問
    rewrittenQuestions: List[str] = [] # 分解/重寫後的子問題
    # 使用 Annotated 來定義如何合併不同節點產出的答案 (此處為累加)
    agent_answers: Annotated[List[dict], accumulate_or_reset] = []

class AgentState(MessagesState):
    """State for individual agent subgraph"""
    question: str = ""
    question_index: int = 0
    final_answer: str = ""
    agent_answers: List[dict] = []