from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode, tools_condition
from functools import partial

from .graph_state import State
from .nodes import *
from .edges import *

def create_agent_graph(llm, tools_list):
    """
    建立 Agent 的決策圖 (Graph)。
    這裡定義了 AI 如何思考、搜尋資料、並整合答案的完整流程。
    """
    # 準備 LLM 與工具，讓 LLM 知道它有哪些「技能」可以使用
    llm_with_tools = llm.bind_tools(tools_list)
    tool_node = ToolNode(tools_list)

    # 建立記憶儲存器，讓系統能記住之前的對話內容
    checkpointer = InMemorySaver()

    # --- 第一部分：建立「搜尋子圖 (Agent Subgraph)」 ---
    # 這個子圖負責：針對單一問題進行反覆搜尋與判斷
    print("Compiling agent subgraph...")
    agent_builder = StateGraph(AgentState)
    
    # 定義節點 (Node)：每個節點都是一個具體的動作
    agent_builder.add_node("agent", partial(agent_node, llm_with_tools=llm_with_tools))
    agent_builder.add_node("tools", tool_node)
    agent_builder.add_node("extract_answer", extract_final_answer) # 從對話中萃取出最終答案
    
    # 定義邊緣 (Edge)：決定節點之間的流轉邏輯
    agent_builder.add_edge(START, "agent")    
    # 根據 LLM 的決定，跳轉到工具節點或結束搜尋
    agent_builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: "extract_answer"})
    agent_builder.add_edge("tools", "agent") # 工具執行完後，回到 agent 繼續思考
    agent_builder.add_edge("extract_answer", END)
    
    agent_subgraph = agent_builder.compile()
    
    # --- 第二部分：建立「主流程圖 (Main Graph)」 ---
    # 這是使用者看到的最高層級流程
    graph_builder = StateGraph(State)
    
    # 1. 總結過往對話內容
    graph_builder.add_node("summarize", partial(analyze_chat_and_summarize, llm=llm))
    # 2. 分析並重寫使用者問題 (Query Rewriting)
    graph_builder.add_node("analyze_rewrite", partial(analyze_and_rewrite_query, llm=llm))
    # 3. 如果問題不清楚，暫停並等待「人類輸入」 (Human-in-the-loop)
    graph_builder.add_node("human_input", human_input_node)
    # 4. 處理具體問題 (調用剛才定義的搜尋子圖)
    graph_builder.add_node("process_question", agent_subgraph)
    # 5. 整合多個答案並產出最終回應 (Map-Reduce 整合)
    graph_builder.add_node("aggregate", partial(aggregate_responses, llm=llm))
    
    # 設定流程關聯
    graph_builder.add_edge(START, "summarize")
    graph_builder.add_edge("summarize", "analyze_rewrite")
    # 這裡會根據「問題是否清楚」來決定跳轉到 human_input 還是執行搜尋
    graph_builder.add_conditional_edges("analyze_rewrite", route_after_rewrite)
    graph_builder.add_edge("human_input", "analyze_rewrite") # 拿到人類回覆後，重新分析問題
    graph_builder.add_edge(["process_question"], "aggregate")
    graph_builder.add_edge("aggregate", END)

    # 最後編譯圖表，並設定在 human_input 節點前要「攔截並暫停」
    agent_graph = graph_builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["human_input"]
    )

    print("✓ Agent graph compiled successfully.")
    return agent_graph