import gradio as gr
from core.chat_interface import ChatInterface
from core.document_manager import DocumentManager
from core.rag_system import RAGSystem

def create_gradio_ui():
    """
    建立 Gradio 網頁介面。
    包含「文件管理」與「聊天對話」兩個分頁。
    """
    rag_system = RAGSystem()
    rag_system.initialize()
    
    doc_manager = DocumentManager(rag_system)
    chat_interface = ChatInterface(rag_system)
    
    def format_file_list():
        """格式化目前知識庫中的檔案清單。"""
        files = doc_manager.get_markdown_files()
        if not files:
            return "📭 目前知識庫中沒有文件"
        return "\n".join([f"{f}" for f in files])
    
    def upload_handler(files, progress=gr.Progress()):
        """處理文件上傳。"""
        if not files:
            return None, format_file_list()
            
        added, skipped = doc_manager.add_documents(
            files, 
            progress_callback=lambda p, desc: progress(p, desc=desc)
        )
        
        gr.Info(f"✅ 已加入: {added} | 已跳過: {skipped}")
        return None, format_file_list()
    
    def clear_handler():
        """清空所有文件。"""
        doc_manager.clear_all()
        gr.Info(f"🗑️ 已移除所有文件")
        return format_file_list()
    
    def chat_handler(msg, hist):
        """處理聊天。"""
        return chat_interface.chat(msg, hist)
    
    def clear_chat_handler():
        """重置聊天對話。"""
        chat_interface.clear_session()
    
    with gr.Blocks(title="Agentic RAG 助手") as demo:
        
        with gr.Tab("文件管理", elem_id="doc-management-tab"):
            gr.Markdown("## 📄 新增參考文件")
            gr.Markdown("請上傳 PDF 或 Markdown 檔案。重複的檔案將會被自動跳過。")
            
            files_input = gr.File(
                label="將 PDF 或 Markdown 檔案拖曳至此",
                file_count="multiple",
                type="filepath",
                height=200,
                show_label=False
            )
            
            add_btn = gr.Button("開始加入文件", variant="primary", size="md")
            
            gr.Markdown("## 📚 目前知識庫中的文件")
            file_list = gr.Textbox(
                value=format_file_list(),
                interactive=False,
                lines = 7,
                max_lines=10,
                elem_id="file-list-box",
                show_label=False
            )
            
            with gr.Row():
                refresh_btn = gr.Button("整理清單", size="md")
                clear_btn = gr.Button("清空全部", variant="stop", size="md")
            
            add_btn.click(
                upload_handler, 
                [files_input], 
                [files_input, file_list], 
                show_progress="corner"
            )
            refresh_btn.click(format_file_list, None, file_list)
            clear_btn.click(clear_handler, None, file_list)
        
        with gr.Tab("AI 對話測試"):
            chatbot = gr.Chatbot(
                height=600, 
                placeholder="針對您的文件內容，向我提問吧！",
                show_label=False
            )
            chatbot.clear(clear_chat_handler)
            
            gr.ChatInterface(fn=chat_handler, chatbot=chatbot)
    
    return demo