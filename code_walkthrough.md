# 🎓 Agentic RAG 逐行級技術深度導讀

本指南將帶您深入每個核心模組的實作細節，包含程式碼片段、變數解釋與執行流程。每個程式碼片段都標註了具體的檔案位置與行數，方便您對照閱讀。

---

## 📦 第一章：Parent-Child Chunking 完整解析

### 1.1 為什麼需要父子塊架構？

**問題背景**：
- 向量搜尋需要「小而精」的文本塊（~400字符），才能讓 Embedding 捕捉到精確的語意。
- 但 LLM 需要「大而全」的上下文（~1500字符），才能避免斷章取義。

**解決方案**：Parent-Child 雙層架構
```
PDF 文件
  ↓ (PyMuPDF4LLM 轉換)
Markdown 文件
  ↓ (MarkdownHeaderTextSplitter 按標題切分)
父塊 (Parent Chunks) - 完整段落，1000-2000 字符
  ↓ (RecursiveCharacterTextSplitter 二次切分)
子塊 (Child Chunks) - 精確片段，400 字符
```

### 1.2 程式碼逐步解析：`document_chunker.py`

#### 步驟 1：初始化切分器
**檔案位置**：[`project/document_chunker.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/document_chunker.py#L13-L25) (第 13-25 行)

```python
def __init__(self):
    # 初始化父塊切分器：根據 Markdown 標題 (#, ##, ###) 進行切分
    self.__parent_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=config.HEADERS_TO_SPLIT_ON,  # [("#", "Header 1"), ("##", "Header 2")]
        strip_headers=False  # 保留標題，讓 LLM 知道這段文字的主題
    )
    # 初始化子塊切分器：將文本切成固定大小的區塊
    self.__child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHILD_CHUNK_SIZE,      # 預設 400 字符
        chunk_overlap=config.CHILD_CHUNK_OVERLAP # 預設 200 字符重疊
    )
```

**作用**：按照 Markdown 的 `#`、`##`、`###` 標題進行初步切分。

#### 步驟 2：合併過小的父塊
**檔案位置**：[`project/document_chunker.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/document_chunker.py#L61-L96) (第 61-96 行)

```python
def __merge_small_parents(self, chunks):
    """合併過小的父塊，避免上下文太過碎片化。"""
    for chunk in chunks:
        if current is None:
            current = chunk
        else:
            current.page_content += "\n\n" + chunk.page_content
            # 合併 metadata
            for k, v in chunk.metadata.items():
                if k in current.metadata:
                    current.metadata[k] = f"{current.metadata[k]} -> {v}"
                else:
                    current.metadata[k] = v

        if len(current.page_content) >= self.__min_parent_size:  # 預設 1000 字符
            merged.append(current)
            current = None
```

**為什麼要合併？**
- 如果某個標題下只有一句話（例如「結論如下：」），單獨存儲沒有意義。
- 合併後，LLM 能看到完整的「前因後果」。

#### 步驟 3：拆分過大的父塊
**檔案位置**：[`project/document_chunker.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/document_chunker.py#L98-L115) (第 98-115 行)

```python
def __split_large_parents(self, chunks):
    """若父塊太大 (超過 Token 限制)，則將其強行拆分。"""
    for chunk in chunks:
        if len(chunk.page_content) > self.__max_parent_size:  # 預設 2000 字符
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.__max_parent_size,
                chunk_overlap=config.CHILD_CHUNK_OVERLAP  # 200 字符重疊
            )
            sub_chunks = splitter.split_documents([chunk])
            split_chunks.extend(sub_chunks)
```

**為什麼要拆分？**
- 防止超出 LLM 的 Context Window（例如 Gemini Flash 的 8K Token 限制）。

#### 步驟 4：建立父子關聯
**檔案位置**：[`project/document_chunker.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/document_chunker.py#L146-L156) (第 146-156 行)

```python
def __create_child_chunks(self, all_parent_pairs, all_child_chunks, parent_chunks, doc_path):
    """核心邏輯：為每個父塊生成對應的子塊，並建立關聯 ID。"""
    for i, p_chunk in enumerate(parent_chunks):
        parent_id = f"{doc_path.stem}_parent_{i}"  # 例如：manual_parent_3
        p_chunk.metadata.update({"source": str(doc_path.stem)+".pdf", "parent_id": parent_id})
        
        all_parent_pairs.append((parent_id, p_chunk))
        # 將父塊進一步切分為更小的子塊用於檢索
        all_child_chunks.extend(self.__child_splitter.split_documents([p_chunk]))
```

**關鍵設計**：
- 每個子塊的 `metadata` 都帶有 `parent_id`。
- 當向量搜尋找到子塊後，系統會用 `parent_id` 去 `parent_store/` 資料夾抓取完整的父塊內容。

---

## 🧠 第二章：LangGraph 決策圖完整解析

### 2.1 Graph 的核心概念

LangGraph 不是線性的「管道」，而是一張「思考地圖」：
- **Node（節點）**：具體的動作，例如「總結對話」、「搜尋資料庫」。
- **Edge（邊緣）**：節點之間的流轉規則，可以是「無條件跳轉」或「條件分支」。
- **State（狀態）**：AI 在思考過程中攜帶的「行李」，例如當前問題、搜尋結果。

### 2.2 主流程圖架構
**檔案位置**：[`project/rag_agent/graph.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/rag_agent/graph.py#L41-L63) (第 41-63 行)

```python
# --- 第二部分：建立「主流程圖 (Main Graph)」 ---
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
graph_builder.add_conditional_edges("analyze_rewrite", route_after_rewrite)
graph_builder.add_edge("human_input", "analyze_rewrite")
graph_builder.add_edge(["process_question"], "aggregate")
graph_builder.add_edge("aggregate", END)
```

**執行流程**：
```
START
  ↓
summarize (總結歷史對話)
  ↓
analyze_rewrite (分析並重寫問題)
  ↓ (條件分支)
  ├─ 問題清楚 → process_question (並行搜尋)
  └─ 問題不清楚 → human_input (暫停等待使用者補充)
       ↓
     analyze_rewrite (重新分析)
```

### 2.3 Map-Reduce 並行處理
**檔案位置**：[`project/rag_agent/edges.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/rag_agent/edges.py#L5-L18) (第 5-18 行)

```python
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
```

**關鍵技術**：`Send` 指令
- 假設使用者問：「Gemini 的定價與安全性如何？」
- `analyze_rewrite` 節點會將問題拆成：
  1. `"Gemini 的定價方案是什麼？"`
  2. `"Gemini 的安全機制有哪些？"`
- `Send` 會**同時啟動兩個獨立的搜尋執行緒**（Map 階段）。
- 最後在 `aggregate` 節點合併答案（Reduce 階段）。

### 2.4 搜尋子圖的反覆思考

#### 函數定義位置
**檔案位置**：[`project/rag_agent/nodes.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/rag_agent/nodes.py#L71-L82) (第 71-82 行)

```python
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
```

#### Graph 中的註冊與循環設定
**檔案位置**：[`project/rag_agent/graph.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/rag_agent/graph.py#L22-L39) (第 22-39 行)

```python
# --- 第一部分：建立「搜尋子圖 (Agent Subgraph)」 ---
agent_builder = StateGraph(AgentState)

# 定義節點 (Node)：每個節點都是一個具體的動作
agent_builder.add_node("agent", partial(agent_node, llm_with_tools=llm_with_tools))
agent_builder.add_node("tools", tool_node)
agent_builder.add_node("extract_answer", extract_final_answer)

# 定義邊緣 (Edge)：決定節點之間的流轉邏輯
agent_builder.add_edge(START, "agent")    
# 根據 LLM 的決定，跳轉到工具節點或結束搜尋
agent_builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: "extract_answer"})
agent_builder.add_edge("tools", "agent") # ← 這裡！工具執行完後，回到 agent 繼續思考
agent_builder.add_edge("extract_answer", END)
```

**執行流程**：
```
START
  ↓
agent_node (第一次調用 LLM，決定要不要搜尋)
  ↓
tools_condition (判斷 LLM 的回應中有沒有 tool_calls)
  ├─ 有 tool_calls → tools (執行 search_child_chunks 或 retrieve_parent_chunks)
  │    ↓
  │  agent_node (LLM 看到搜尋結果後繼續思考) ← 這裡形成循環！
  │    ↓
  │  tools_condition (再次判斷)
  │    └─ 可能再次調用 tools，或者結束
  │
  └─ 沒有 tool_calls → extract_answer (萃取最終答案)
       ↓
      END
```

**為什麼要循環？**
- 第一次搜尋可能找不到答案，LLM 會重新改寫查詢再搜一次。
- 這就是「Agentic」的核心：AI 能自主決定「要不要再試一次」。

---

## 🔎 第三章：Hybrid Search 雙向量機制

### 3.1 為什麼需要兩種向量？

**Dense Embedding（稠密向量）**：
- 模型：`BAAI/bge-m3`
- 特性：理解「語意」，例如「付款」≈「支付」≈「結帳」。
- 缺點：對特殊術語（如產品代號 `TX-900`）不敏感。

**Sparse Embedding（稀疏向量）**：
- 模型：`Qdrant/bm25` (類似 TF-IDF)
- 特性：精確匹配「關鍵字」，例如 `TX-900` 必須完全一樣。
- 缺點：無法理解同義詞。

### 3.2 Hybrid Search 實作
**檔案位置**：[`project/db/vector_db_manager.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/db/vector_db_manager.py#L54-L69) (第 54-69 行)

```python
def get_collection(self, collection_name) -> QdrantVectorStore:
    """
    獲取向量資料庫的連線對象。
    這裡啟用了 HYBRID 檢索模式 (語意 + 關鍵字)。
    """
    return QdrantVectorStore(
        client=self.__client,
        collection_name=collection_name,
        embedding=self.__dense_embeddings,        # 稠密向量
        sparse_embedding=self.__sparse_embeddings, # 稀疏向量
        retrieval_mode=RetrievalMode.HYBRID,      # 混合模式！
        sparse_vector_name=config.SPARSE_VECTOR_NAME
    )
```

**搜尋流程**：
```
使用者查詢："TX-900 的安全性如何？"
  ↓
Dense Search: 找到「安全性」、「安全機制」相關的文本
Sparse Search: 精確匹配「TX-900」
  ↓
Qdrant 自動加權合併兩者的得分 (使用 RRF 演算法)
  ↓
返回最相關的文本塊
```

### 3.3 工具調用流程

#### 第一階段：搜尋子塊
**檔案位置**：[`project/rag_agent/tools.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/rag_agent/tools.py#L14-L31) (第 14-31 行)

```python
def _search_child_chunks(self, query: str, k: int) -> List[dict]:
    """
    搜尋最相關的子文本塊。
    這裡使用了 similarity_search 並設定了門檻值 (score_threshold)。
    """
    results = self.collection.similarity_search(query, k=k, score_threshold=0.7)
    return [
        {
            "content": doc.page_content,      # 子塊內容
            "parent_id": doc.metadata.get("parent_id", ""),  # 父塊 ID
            "source": doc.metadata.get("source", "")
        }
        for doc in results
    ]
```

#### 第二階段：獲取父塊
**檔案位置**：[`project/rag_agent/tools.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/rag_agent/tools.py#L33-L37) (第 33-37 行)

```python
def _retrieve_parent_chunks(self, parent_ids: List[str]) -> List[dict]:
    """根據 ID 獲取完整的父文本上下文。"""
    return self.parent_store_manager.load_many(parent_ids)
```

**兩階段檢索的優勢**：
1. 第一階段用子塊搜尋，精確度高。
2. 第二階段獲取父塊，上下文完整。

---

## 🤖 第四章：Human-in-the-Loop 暫停機制

### 4.1 為什麼需要暫停？

當 AI 遇到模糊問題（例如「它怎麼樣？」），與其亂猜，不如直接問使用者。

### 4.2 實作細節
**檔案位置**：[`project/rag_agent/graph.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/rag_agent/graph.py#L65-L69) (第 65-69 行)

```python
# 最後編譯圖表，並設定在 human_input 節點前要「攔截並暫停」
agent_graph = graph_builder.compile(
    checkpointer=checkpointer,           # 記憶儲存器
    interrupt_before=["human_input"]     # 在 human_input 節點前暫停
)
```

**執行流程**：
```
analyze_rewrite (判斷問題是否清楚)
  ↓
route_after_rewrite (條件分支)
  ↓ (問題不清楚)
human_input (系統暫停，等待使用者輸入) ← Checkpoint 存檔點
  ↓ (使用者在 Gradio 介面補充說明)
analyze_rewrite (重新分析問題)
```

### 4.3 Checkpoint 機制
**檔案位置**：[`project/core/chat_interface.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/core/chat_interface.py#L14-L17) (第 14-17 行)

```python
result = self.rag_system.agent_graph.invoke(
    {"messages": [HumanMessage(content=message.strip())]},
    self.rag_system.get_config()  # 包含 thread_id，用於區分不同使用者的對話
)
```

**Checkpoint 的作用**：
- 每次執行到 `human_input` 前，系統會將當前狀態（State）存入記憶體。
- 使用者回覆後，系統從「斷點」繼續執行，而不是重新開始。

---

## 💡 給同學的進階思考題

1. **Parent-Child 的 ID 設計**：為什麼不直接把父塊也存入向量資料庫，而要用 JSON 檔案分開存？（提示：向量資料庫的儲存成本）

2. **Map-Reduce 的效能優化**：如果問題被拆成 5 個子問題，系統會同時啟動 5 個 LLM 調用嗎？（提示：看 `Send` 的實作）

3. **Hybrid Search 的權重**：Dense 和 Sparse 的得分是如何合併的？（提示：Qdrant 的 RRF 演算法）

4. **Human-in-the-Loop 的限制**：如果使用者一直不回覆，系統會怎麼處理？（提示：看 Gradio 的 timeout 設定）

---

## 📚 程式碼索引

### 核心模組
- **配置中心**：[`project/config.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/config.py)
- **文件切分**：[`project/document_chunker.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/document_chunker.py)
- **PDF 轉換**：[`project/util.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/util.py)

### RAG 系統
- **系統核心**：[`project/core/rag_system.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/core/rag_system.py)
- **文件管理**：[`project/core/document_manager.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/core/document_manager.py)
- **對話介面**：[`project/core/chat_interface.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/core/chat_interface.py)

### 資料庫
- **向量資料庫**：[`project/db/vector_db_manager.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/db/vector_db_manager.py)
- **父塊儲存**：[`project/db/parent_store_manager.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/db/parent_store_manager.py)

### Agent 決策圖
- **圖定義**：[`project/rag_agent/graph.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/rag_agent/graph.py)
- **節點邏輯**：[`project/rag_agent/nodes.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/rag_agent/nodes.py)
- **邊緣條件**：[`project/rag_agent/edges.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/rag_agent/edges.py)
- **狀態定義**：[`project/rag_agent/graph_state.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/rag_agent/graph_state.py)
- **工具定義**：[`project/rag_agent/tools.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/rag_agent/tools.py)
- **提示詞**：[`project/rag_agent/prompts.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/rag_agent/prompts.py)
- **資料架構**：[`project/rag_agent/schemas.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/rag_agent/schemas.py)

### UI 介面
- **Gradio 介面**：[`project/ui/gradio_app.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/ui/gradio_app.py)
- **CSS 樣式**：[`project/ui/css.py`](file:///Users/luozijia/class_/agentic-rag-for-dummies/project/ui/css.py)

---

> [!TIP]
> 建議搭配 VS Code 的「Go to Definition」功能（`Cmd+Click`），追蹤每個函數的呼叫鏈。所有檔案路徑都是可點擊的連結，可以直接跳轉到對應位置！
