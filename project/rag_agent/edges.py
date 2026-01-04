from typing import Literal
from langgraph.types import Send
from .graph_state import State

def route_after_rewrite(state: State) -> Literal["human_input", "process_question"]:
    """
    決策邊緣：決定下一步要去哪裡？
    1. 如果問題不清楚 -> 找人類澄清 (human_input)
    2. 如果問題清楚   -> 分解任務並開始並行搜尋 (process_question)
    """
    if not state.get("questionIsClear", False):
        return "human_input"
    else:
        # 使用 Send 指令實現「Fan-out」(並行處理多個子問題)
        return [
                Send("process_question", {"question": query, "question_index": idx, "messages": []})
                for idx, query in enumerate(state["rewrittenQuestions"])
            ]