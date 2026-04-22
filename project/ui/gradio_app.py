import os

import gradio as gr
from core.chat_interface import ChatInterface
from core.document_manager import DocumentManager
from core.rag_system import RAGSystem

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "..", "assets")


def create_gradio_ui():
    rag_system = RAGSystem()
    rag_system.initialize()

    doc_manager = DocumentManager(rag_system)
    chat_interface = ChatInterface(rag_system)

    def format_file_list():
        files = doc_manager.get_markdown_files()
        if not files:
            return "No documents available in the knowledge base"
        return "\n".join(files)

    def format_kb_status():
        status = doc_manager.get_storage_status()
        return (
            f"collection_name: {status['collection_name']}\n"
            f"markdown_files: {status['markdown_files']}\n"
            f"parent_store_files: {status['parent_files']}\n"
            f"vector_points: {status['vector_points']}\n"
            f"collection_exists: {status['collection_exists']}"
        )

    def upload_handler(files, progress=gr.Progress()):
        if not files:
            return None, format_file_list(), format_kb_status()

        added, skipped = doc_manager.add_documents(
            files, progress_callback=lambda p, desc: progress(p, desc=desc)
        )
        gr.Info(f"Added: {added} | Skipped: {skipped}")
        return None, format_file_list(), format_kb_status()

    def clear_handler():
        try:
            status = doc_manager.clear_all()
            gr.Info(
                "Knowledge base cleared. "
                f"collection={status['collection_name']} markdown={status['markdown_files']} "
                f"parent={status['parent_files']} vector_points={status['vector_points']}"
            )
        except Exception as exc:
            gr.Warning(f"Clear failed: {exc}")
        return format_file_list(), format_kb_status()

    def chat_handler(msg, hist):
        for chunk in chat_interface.chat(msg, hist):
            yield chunk

    def clear_chat_handler():
        chat_interface.clear_session()

    with gr.Blocks(title="Agentic RAG") as demo:
        with gr.Tab("Documents", elem_id="doc-management-tab"):
            gr.Markdown("## Add New Documents")
            gr.Markdown("Upload PDF or Markdown files. Duplicates will be skipped.")

            files_input = gr.File(
                label="Drop PDF or Markdown files here",
                file_count="multiple",
                type="filepath",
                height=200,
                show_label=False,
            )

            add_btn = gr.Button("Add Documents", variant="primary", size="md")

            gr.Markdown("## Current Documents in the Knowledge Base")
            file_list = gr.Textbox(
                value=format_file_list(),
                interactive=False,
                lines=7,
                max_lines=10,
                elem_id="file-list-box",
                show_label=False,
            )

            gr.Markdown("## Knowledge Base Status")
            kb_status_box = gr.Textbox(
                value=format_kb_status(),
                interactive=False,
                lines=4,
                max_lines=6,
                show_label=False,
            )

            with gr.Row():
                refresh_btn = gr.Button("Refresh", size="md")
                clear_btn = gr.Button("Clear All", variant="stop", size="md")

            add_btn.click(
                upload_handler,
                [files_input],
                [files_input, file_list, kb_status_box],
                show_progress="corner",
            )
            refresh_btn.click(lambda: (format_file_list(), format_kb_status()), None, [file_list, kb_status_box])
            clear_btn.click(clear_handler, None, [file_list, kb_status_box])

        with gr.Tab("Chat"):
            chatbot = gr.Chatbot(
                height=720,
                placeholder="<strong>Ask me anything!</strong><br><em>I'll search, reason, and answer.</em>",
                show_label=False,
                avatar_images=(None, os.path.join(ASSETS_DIR, "chatbot_avatar.png")),
                layout="bubble",
            )
            chatbot.clear(clear_chat_handler)

            gr.ChatInterface(fn=chat_handler, chatbot=chatbot)

    return demo
