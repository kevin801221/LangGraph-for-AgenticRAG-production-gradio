def get_conversation_summary_prompt() -> str:
    """獲取『對話摘要』的提示詞。"""
    return """
        Summarize the key topics and context from this conversation in 1-2 concise sentences.
...
        """

def get_query_analysis_prompt() -> str:
    """獲取『問題分析與重寫』的提示詞。"""
    return """
        Rewrite the user query so it can be used for document retrieval.
...
        """

def get_rag_agent_prompt() -> str:
    """獲取『搜尋 Agent』的核心指令。"""
    return """
        You are a retrieval-augmented assistant.
...
        """

def get_aggregation_prompt() -> str:
    """獲取『結果整合』的提示詞。"""
    return """
        You are merging multiple retrieved answers into a final response.
...
        """