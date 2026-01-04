import gradio as gr
from ui.css import custom_css
from ui.gradio_app import create_gradio_ui

if __name__ == "__main__":
    # 建立 Gradio UI 介面
    demo = create_gradio_ui()
    print("\n🚀 正在啟動 RAG 助手...")
    # 啟動網頁伺服器，並套用自定義 CSS
    demo.launch(css=custom_css)