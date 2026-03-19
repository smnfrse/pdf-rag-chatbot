"""
Simplified Upload-Only RAG Chatbot with Gradio.
Users must upload a PDF before chatting.
"""

import gradio as gr
from rag import (
    create_llm, get_embeddings, load_pdf, create_index, create_chatbot,
    load_pdfs, create_index_from_documents, summarize_document
)


# Initialize shared LLM and embeddings at startup (reusable across sessions)
print("Initializing LLM and embeddings...")
llm = create_llm()
embeddings = get_embeddings()
print("Ready!")


def format_summaries(summaries: list[dict]) -> str:
    """
    Convert summaries list to HTML for display.

    Args:
        summaries: List of dicts with 'filename' and 'summary' keys

    Returns:
        HTML string with formatted summaries
    """
    if not summaries:
        return "<p>No documents loaded yet.</p>"

    html = "<div style='font-family: sans-serif;'>"
    for i, item in enumerate(summaries, 1):
        html += f"<h4 style='color: #2563eb; margin-top: 1em;'>Document {i}: {item['filename']}</h4>"
        html += f"<p style='margin-left: 1em; line-height: 1.6;'>{item['summary']}</p>"
        if i < len(summaries):
            html += "<hr style='margin: 1em 0; border: none; border-top: 1px solid #ddd;'>"
    html += "</div>"
    return html


def process_upload(pdf_files):
    """
    PRocess uploaded PDF files and create a new chatbot instance.

    Args:
        pdf_files: Gradio File object(s) containing the uploaded PDF(s)

    Returns:
        Tuple of (chatbot_instance, status_message, welcome_message, summaries_html)
    """
    if pdf_files is None:
        return None, "⚠️ No files uploaded", [], "<p>No documents loaded yet.</p>"

    # Handle single file or list of files
    if not isinstance(pdf_files, list):
        pdf_files = [pdf_files]

    if len(pdf_files) == 0:
        return None, "⚠️ No files uploaded", [], "<p>No documents loaded yet.</p>"

    try:
        # Load all PDFs
        file_paths = [f.name for f in pdf_files]
        print(f"Loading {len(file_paths)} PDF(s)...")
        documents = load_pdfs(file_paths)

        # Generate individual summaries
        print("Generating summaries...")
        summaries = []
        for i, doc in enumerate(documents, 1):
            print(f"  Summarizing document {i}/{len(documents)}...")
            summary = summarize_document(doc, llm)
            summaries.append({
                'filename': doc.metadata['file_name'],
                'summary': summary
            })

        # Build combined index
        print("Building combined vector index...")
        index = create_index_from_documents(documents, embeddings)

        # Create chatbot
        print("Creating chatbot...")
        chatbot = create_chatbot(index, llm)

        # Format outputs
        status = f"✅ Successfully loaded {len(documents)} document(s)"
        summaries_html = format_summaries(summaries)

        doc_names = ", ".join([doc.metadata['file_name'] for doc in documents])
        welcome = [
            {
                "role": "assistant",
                "content": f"Hello! I've loaded {len(documents)} document(s): {doc_names}. Ask me anything about them!"
            }
        ]

        print("Chatbot ready!")
        return chatbot, status, welcome, summaries_html

    except Exception as e:
        error_msg = f"❌ Error loading PDFs: {str(e)}"
        print(error_msg)
        return None, error_msg, [], "<p>Error loading documents.</p>"


def respond(message, history, chatbot_state):
    """
    THis function handles chat interaction with the RAG chatbot.

    Args:
        message: User's input message
        history: Chat history (list of message dicts with 'role' and 'content')
        chatbot_state: The current chatbot instance (or None)

    Returns:
        Updated chat history with the new exchange
    """
    # Check if chatbot exists
    if chatbot_state is None:
        error_response = [
            {"role": "user", "content": message},
            {"role": "assistant", "content": "⚠️ Please upload a PDF document first before asking questions."}
        ]
        return history + error_response

    # Get response from chatbot
    try:
        response = chatbot_state.chat(message)
        bot_message = str(response)

        # Append to history in Gradio message format
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": bot_message})
        return history

    except Exception as e:
        error_msg = f"❌ Error: {str(e)}"
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": error_msg})
        return history


# Build Gradio interface
with gr.Blocks(title="PDF Chatbot - Upload & Ask") as demo:
    gr.Markdown("# PDF Chatbot")
    gr.Markdown("Upload PDFs and ask questions about them.")

    # State to hold chatbot instance
    chatbot_state = gr.State(None)

    with gr.Row():
        with gr.Column(scale=1):
            # Upload section
            gr.Markdown("### 1. Upload PDFs")
            pdf_input = gr.File(
                label="Choose PDF Files",
                file_types=[".pdf"],
                file_count="multiple",
                type="filepath"
            )
            upload_btn = gr.Button("Load Documents", variant="primary")
            status_text = gr.Textbox(
                label="Status",
                value="No documents loaded. Please upload PDF(s).",
                interactive=False
            )

            # Summaries section
            with gr.Accordion(label="Document Summaries", open=True):
                summaries_html = gr.HTML(value="<p>No documents loaded yet.</p>")

        with gr.Column(scale=2):
            # Chat section
            gr.Markdown("### 2. Ask Questions")
            chatbot_ui = gr.Chatbot(
                label="Chat",
                height=200
            )
            msg_input = gr.Textbox(
                label="Your Question",
                placeholder="Ask something about the documents...",
                lines=2
            )
            send_btn = gr.Button("Send", variant="primary")
            clear_btn = gr.Button("Clear Chat")

    # Event handlers
    upload_btn.click(
        fn=process_upload,
        inputs=[pdf_input],
        outputs=[chatbot_state, status_text, chatbot_ui, summaries_html]
    )

    send_btn.click(
        fn=respond,
        inputs=[msg_input, chatbot_ui, chatbot_state],
        outputs=[chatbot_ui]
    ).then(
        lambda: "",  # Clear input after sending
        outputs=[msg_input]
    )

    msg_input.submit(
        fn=respond,
        inputs=[msg_input, chatbot_ui, chatbot_state],
        outputs=[chatbot_ui]
    ).then(
        lambda: "",
        outputs=[msg_input]
    )

    clear_btn.click(
        fn=lambda: [],
        outputs=[chatbot_ui]
    )



if __name__ == "__main__":
    demo.launch(share=True)
