# PDF RAG Chatbot

A chatbot that lets you upload PDF documents and ask questions about their contents. Built with LlamaIndex and Groq, deployed as a web app using Gradio.

I built this as part of a data science bootcamp to get hands-on experience with LLMs and retrieval-augmented generation. The goal was to go beyond just calling an API — I wanted to understand the full pipeline from document ingestion and chunking through to embedding, retrieval, and conversational memory.

## How it works

1. Upload one or more PDFs through the web interface
2. The app chunks the text, generates embeddings, and builds a vector index
3. Each document gets an automatic summary
4. You can then ask questions — the chatbot retrieves relevant chunks and uses an LLM to answer

## Setup

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Groq API key (get one at https://console.groq.com/keys).

## Usage

```bash
python app.py
```

This starts a Gradio web interface where you can upload PDFs and chat.

## Stack

- **LLM**: Groq (llama-3.3-70b-versatile)
- **RAG framework**: LlamaIndex
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2 (local, via HuggingFace)
- **PDF parsing**: pymupdf4llm
- **Web UI**: Gradio
