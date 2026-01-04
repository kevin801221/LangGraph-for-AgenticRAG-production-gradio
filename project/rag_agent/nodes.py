from langchain_core.messages import SystemMessage, HumanMessage, RemoveMessage, AIMessage
from .graph_state import State, AgentState
from .schemas import QueryAnalysis
from .prompts import *

def analyze_chat_and_summarize(state: State, llm):
    """
    分析對話並進行總結。
    如果對話過長，會將之前的內容濃縮為摘要，減少 Token 消耗並保留上下文。
    """
    if len(state["messages"]) < 4:
        return {"conversation_summary": ""}
    
    relevant_msgs = [
        msg for msg in state["messages"][:-1]
        if isinstance(msg, (HumanMessage, AIMessage))
        and not getattr(msg, "tool_calls", None)
    ]

    if not relevant_msgs:
        return {"conversation_summary": ""}
    
    conversation = "Conversation history:\n"
    for msg in relevant_msgs[-6:]:
        role = "使用者" if isinstance(msg, HumanMessage) else "助手"
        conversation += f"{role}: {msg.content}\n"

    summary_response = llm.with_config(temperature=0.2).invoke([SystemMessage(content=get_conversation_summary_prompt())] + [HumanMessage(content=conversation)])
    # 重置 agent_answers，為新的提問做準備
    return {"conversation_summary": summary_response.content, "agent_answers": [{"__reset__": True}]}

def analyze_and_rewrite_query(state: State, llm):
    """
    分析使用者的提問，並將其重寫為更適合搜尋的子問題。
    如果問題不明確，會要求使用者提供更多資訊。
    """
    last_message = state["messages"][-1]
    conversation_summary = state.get("conversation_summary", "")

    context_section = (f"對話上下文:\n{conversation_summary}\n" if conversation_summary.strip() else "") + f"使用者提問:\n{last_message.content}\n"

    # 使用結構化輸出，確保 LLM 回傳正確的 JSON 格式
    llm_with_structure = llm.with_config(temperature=0.1).with_structured_output(QueryAnalysis)
    response = llm_with_structure.invoke([SystemMessage(content=get_query_analysis_prompt())] + [HumanMessage(content=context_section)])

    if len(response.questions) > 0 and response.is_clear:
        # 清理舊消息，保持對話視窗整潔
        delete_all = [
            RemoveMessage(id=m.id)
            for m in state["messages"]
            if not isinstance(m, SystemMessage)
        ]
        return {
            "questionIsClear": True,
            "messages": delete_all,
            "originalQuery": last_message.content,
            "rewrittenQuestions": response.questions
        }
    else:
        # 如果不清楚，回傳澄清要求
        clarification = response.clarification_needed if (response.clarification_needed and len(response.clarification_needed.strip()) > 10) else "我需要更多核心資訊才能理解您的問題。"
        return {
            "questionIsClear": False,
            "messages": [AIMessage(content=clarification)]
        }

def human_input_node(state: State):
    """人工輸入節點：用於中斷流程並等待使用者回應。"""
    return {}

def agent_node(state: AgentState, llm_with_tools):
    """
    搜尋 Node：核心的 RAG 執行單元。
    它會使用工具 (搜尋資料庫) 並根據結果進行思考。
    """
    sys_msg = SystemMessage(content=get_rag_agent_prompt())    
    if not state.get("messages"):
        human_msg = HumanMessage(content=state["question"])
        response = llm_with_tools.invoke([sys_msg] + [human_msg])
        return {"messages": [human_msg, response]}
    
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}

def extract_final_answer(state: AgentState):
    """從搜尋結果中萃取出最終的答案片段。"""
    for msg in reversed(state["messages"]):
        if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
            res = {
                "final_answer": msg.content,
                "agent_answers": [{
                    "index": state["question_index"],
                    "question": state["question"],
                    "answer": msg.content
                }]
            }
            return res
    return {
        "final_answer": "無法生成答案。",
        "agent_answers": [{
            "index": state["question_index"],
            "question": state["question"],
            "answer": "無法從資料中找到答案。"
        }]
    }

def aggregate_responses(state: State, llm):
    """
    Map-Reduce 的 Reduce 階段。
    將多個子問題的搜尋結果整合，產出最終最完整的回答。
    """
    if not state.get("agent_answers"):
        return {"messages": [AIMessage(content="對不起，無法從知識庫中找到相關資訊。")]}

    # 按照原本的提問順序排序答案
    sorted_answers = sorted(state["agent_answers"], key=lambda x: x["index"])

    formatted_answers = ""
    for i, ans in enumerate(sorted_answers, start=1):
        formatted_answers += (f"\n搜尋答案 {i}:\n"f"{ans['answer']}\n")

    user_message = HumanMessage(content=f"""原始提問: {state["originalQuery"]}\n搜尋到的片段:{formatted_answers}""")
    # 進行最終合成
    synthesis_response = llm.invoke([SystemMessage(content=get_aggregation_prompt())] + [user_message])
    
    return {"messages": [AIMessage(content=synthesis_response.content)]}