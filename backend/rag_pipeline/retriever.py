# Setting up dependencies
import os
import time
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI

# Getting the vectorstore from the ingest module
from rag_pipeline.ingest import get_vectorstore

load_dotenv()
class Session_Manager:
    """
    **Purpose**
        Manages conversational RAG sessions in memory. Each session maintains 
        its own chain and conversation history, identified by a unique session ID.

    **Class Attributes**
        - sessions: A dictionary mapping session IDs to their corresponding chain and memory.
        - k: The number of documents to retrieve from the vectorstore for each query.
        - vectorstore: An instance of Chroma connected to the ChromaDB vectorstore.
        - llm: The Azure model to use for the conversational chain.

    **Developer Notes**
        Sessions are stored in memory and will be lost if the backend container restarts.
    """

    def __init__(self, k: int = 2):
        """
        **Purpose**
            Initialize the Session Manager with a number of documents to retrieve.

        **Parameters**
            - k: Number of documents to retrieve per query.
        """
        self._sessions: dict[str, dict] = {}
        self._k = k
        self._vectorstore: Chroma = get_vectorstore()
        self._llm = ChatOpenAI(base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
                               api_key=os.getenv("AZURE_OPENAI_API_KEY"),
                               model=os.getenv("AZURE_DEPLOYMENT_NAME"),
                               timeout=60.0)

    def query(self, session_id: str, question: str) -> dict:
        """
        **Purpose**
            Process a conversational RAG query within a specific session. Retrieves 
            relevant documents from the vectorstore, incorporates conversation history, 
            generates an answer using the LLM, and updates the session history.

        **Parameters**
            - session_id: Unique identifier for the conversational session.
            - question: The user's query string to be answered using RAG.

        **Returns**
            - response: A dictionary containing the following.
                - answer: The generated response from the LLM.
                - contexts: List of retrieved document contents used for context.
                - sources: List of document titles/sources corresponding to the contexts.
                - history_length: Current number of question-answer pairs in the session.

        **Developer Notes**
            1. Creates a new session if the session_id doesn't exist
            2. Performs similarity search on the vectorstore to retrieve k relevant documents
            3. Constructs a prompt with retrieved context, conversation history, and the question
            4. Invokes the LLM to generate an answer
            5. Appends the question-answer pair to the session history
            6. Returns the answer along with metadata about contexts and sources
        """
        # Create a new session ID if not made already
        if session_id not in self._sessions:
            self._sessions[session_id] = {"history": []}

        # Retrieve relevant documents from the vectorstore
        retrieval_start = time.time()
        docs = self._vectorstore.similarity_search(question, k=self._k)
        print(f"DEBUG: Retrieval took {time.time() - retrieval_start:.2f}s", flush=True)

        # Build the prompt
        history = self._sessions[session_id]["history"]
        context = "\n\n".join([doc.page_content for doc in docs])
        history_text = "\n".join([f"Human: {h}\nAssistant: {a}" for h, a in history])
        prompt = f"""Context:\n{context}\n\n
                     Conversation so far:\n{history_text}\n\n
                     Question: {question}\n
                     Answer:"""
        
        # Generate the answer using the LLM
        gen_start = time.time()
        answer = self._llm.invoke(prompt).content
        print(f"DEBUG: Generation took {time.time() - gen_start:.2f}s", flush=True)

        history.append((question, answer))

        response = {"answer": answer,
                    "contexts": [doc.page_content for doc in docs],
                    "sources": [doc.metadata.get("title", "Unknown") for doc in docs],
                    "history_length": len(history)}

        return response
    
    def clear_session(self, session_id: str) -> None:
        """
        **Purpose**
            Remove a session from memory, resetting its conversation history.

        **Parameters**
            - session_id: Unique identifier for the session.
        """
        self._sessions.pop(session_id, None)
