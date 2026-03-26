# Setting up dependencies
import os
import chromadb
from datasets import load_dataset
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import AzureChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

def get_vectorstore() -> Chroma:
    """
    **Purpose**
        Return a Chroma vectorstore connected to the running ChromaDB container.

    **Returns**
        - vectorstore: An instance of Chroma configured with OpenAI embeddings.
    """
    # Get environment variables for ChromaDB connection and OpenAI embeddings
    CHROMA_HOST = os.getenv("CHROMA_HOST")
    CHROMA_PORT = int(os.getenv("CHROMA_PORT"))
    COLLECTION_NAME = os.getenv("CHROMA_COLLECTION")

    # Set up the Chroma vectorstore with OpenAI embeddings and connect
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(client=client,
                         collection_name=COLLECTION_NAME,
                         embedding_function=embeddings)
    
    return vectorstore

def ingest_squad(num_samples: int = 500) -> dict:
    """
    **Purpose**
        Loads SQuAD validation split and adds unique paragraphs into ChromaBD
        (where each paragraph is turned into an embedding vector).

    **Returns**
        - num_unique_paragraphs: The number of unique paragraphs ingested into ChromaDB.

    **Developer Notes**
        The original SQuAD dataset contains a lot of data (~87K questions for training
        set and ~10K for validation). For demonstration purposes, we limit the number
        of samples ingested to 500 by default.

        The SQuAD dataset also provides the context for each question (a paragraph) and 
        does NOT provide the original document structure. This means that we'll only
        be chunking each article by paragraph without overlapping content across paragraphs.
        In a real-world scenario, you would want to ingest the full documents and then chunk
        them to preserve context across paragraphs.
    """
    # Load the SQuAD validation split (or a subset if num_samples is set)
    dataset = load_dataset("rajpurkar/squad", split=f"validation[:{num_samples}]")

    # Keep track of unique paragraphs to avoid duplicates
    paragraphs_seen = set()
    documents = []

    for entry in dataset:
        entry_article_context = entry["context"]
        entry_article_title = entry["title"]

        # Check if paragraph has already been seen to avoid duplicates
        if entry_article_context not in paragraphs_seen:
            paragraphs_seen.add(entry_article_context)
            document = Document(page_content=entry_article_context,
                                metadata={"title": entry_article_title})
            documents.append(document)

    # Store the documents (unique paragraphs) in ChromaDB
    vectorstore = get_vectorstore()
    vectorstore.add_documents(documents)

    # Return the number of unique paragraphs ingested
    num_unique_paragraphs = len(paragraphs_seen)

    return num_unique_paragraphs

def reset_database():
    """
    **Purpose**
        Deletes all documents from the ChromaDB collection. Useful for resetting
        the state during development or testing.
    """
    vectorstore = get_vectorstore()
    existing_ids = vectorstore.get()["ids"]
    
    if existing_ids:
        vectorstore.delete(ids=existing_ids)
