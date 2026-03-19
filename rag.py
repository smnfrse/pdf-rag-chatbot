"""
Simplified RAG implementation for upload-only chatbot.
No persistence, no default documents, ephemeral indexing only.
"""

import os
from dotenv import load_dotenv
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.chat_engine import ContextChatEngine
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
import pymupdf4llm


# Load environment variables
load_dotenv()


def create_llm(model: str = "llama-3.3-70b-versatile", temperature: float = 0.01) -> Groq:
    """
    CReate and configure the Groq LLM instance.

    Args:
        model: The Groq model to use
        temperature: Sampling temperature

    Returns:
        Configured Groq LLM instance
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment")

    return Groq(
        model=model,
        api_key=api_key,
        temperature=temperature,
        max_tokens=512
    )


def get_embeddings(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> HuggingFaceEmbedding:
    """
    Get the HuggingFace embeddings model.

    Args:
        model_name: Name of the sentence transformer model

    Returns:
        HuggingFace embedding model instance
    """
    return HuggingFaceEmbedding(model_name=model_name)


def load_pdf(file_path: str) -> Document:
    """
    LOad a single PDF file using pymupdf4llm.

    Args:
        file_path: Path to the PDF file

    Returns:
        LlamaIndex Document object containing the PDF content

    Raises:
        FileNotFoundError: If the PDF file doesn't exist
        ValueError: If the file is not a valid PDF
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    if not file_path.lower().endswith('.pdf'):
        raise ValueError(f"File must be a PDF: {file_path}")

    # Extract markdown-formatted text from PDF
    md_text = pymupdf4llm.to_markdown(file_path)

    # Create a LlamaIndex Document
    document = Document(
        text=md_text,
        metadata={
            "file_path": file_path,
            "file_name": os.path.basename(file_path)
        }
    )

    return document


def load_pdfs(file_paths: list[str]) -> list[Document]:
    """
    Load mutipke PDF files using pymupdf4llm.

    Args:
        file_paths: List of paths to PDF files

    Returns:
        List of LlamaIndex Document objects containing the PDF contents

    Raises:
        FileNotFoundError: If any PDF file doesn't exist
        ValueError: If any file is not a valid PDF
    """
    documents = []
    for file_path in file_paths:
        document = load_pdf(file_path)
        documents.append(document)
    return documents


def create_index(
    document: Document,
    embed_model: HuggingFaceEmbedding,
    chunk_size: int = 800,
    chunk_overlap: int = 150
) -> VectorStoreIndex:
    """
    Create an ephemeral vector index from a document.
    No persistence - index exists only in memory.

    Args:
        document: The document to index
        embed_model: The embedding model to use
        chunk_size: Size of text chunks for splitting
        chunk_overlap: Overlap between consecutive chunks

    Returns:
        VectorStoreIndex built from the document
    """
    # Split document into chunks
    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    nodes = splitter.get_nodes_from_documents([document])

    # Build vector index (in-memory only)
    index = VectorStoreIndex(
        nodes=nodes,
        embed_model=embed_model,
        show_progress=True
    )

    return index


def create_index_from_documents(
    documents: list[Document],
    embed_model: HuggingFaceEmbedding,
    chunk_size: int = 800,
    chunk_overlap: int = 150
) -> VectorStoreIndex:
    """
    Create an ephemeral vector index from multiple documentd.
    No persistence - index exists only in memory.

    Args:
        documents: List of documents to index
        embed_model: The embedding model to use
        chunk_size: Size of text chunks for splitting
        chunk_overlap: Overlap between consecutive chunks

    Returns:
        VectorStoreIndex built from all documents
    """
    # Split all documents into chunks
    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    nodes = splitter.get_nodes_from_documents(documents)

    # Build vector index (in-memory only)
    index = VectorStoreIndex(
        nodes=nodes,
        embed_model=embed_model,
        show_progress=True
    )

    return index


def summarize_document(document: Document, llm: Groq) -> str:
    """
    Generate a summary for a single document using the LLM.

    Args:
        document: The document to summaride
        llm: The LLM instance to use for generation

    Returns:
        Summary text (3-5 sentences)
    """
    # Create a temporary index from just this document
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Use smaller chunks for summarization
    splitter = SentenceSplitter(chunk_size=800, chunk_overlap=150)
    nodes = splitter.get_nodes_from_documents([document])

    # Build temporary index
    temp_index = VectorStoreIndex(nodes=nodes, embed_model=embed_model, show_progress=False)

    # Create query engine
    query_engine = temp_index.as_query_engine(llm=llm, similarity_top_k=3)

    # Query for summary
    summary_query = "Please provide a concise summary of this document in 3-5 sentences."
    response = query_engine.query(summary_query)

    return str(response)


def create_chatbot(
    index: VectorStoreIndex,
    llm: Groq,
    similarity_top_k: int = 2,
    system_prompt = None
) -> ContextChatEngine:
    """
    Create a RAG chatbot with memory from a vector index.

    Args:
        index: The vector index to use for retrieval
        llm: The LLM instance for generation
        similarity_top_k: Number of similar chunks to retrieve
        system_prompt: Optional system prompt for the chatbot

    Returns:
        ContextChatEngine configured for RAG with memory
    """
    # Create retriever from index
    retriever = index.as_retriever(similarity_top_k=similarity_top_k)

    # Set up chat memory
    memory = ChatMemoryBuffer.from_defaults(token_limit=3000)

    # Default system prompt
    if system_prompt is None:
        system_prompt = (
            "You are a helpful assistant that answers questions based on the provided document. "
            "Use the context from the document to provide accurate answers. "
            "If the answer is not in the document, say so clearly."
        )

    # Create chat engine with context and memory
    chat_engine = ContextChatEngine.from_defaults(
        retriever=retriever,
        llm=llm,
        memory=memory,
        system_prompt=system_prompt
    )

    return chat_engine
