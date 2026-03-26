import os
import uuid
import httpx
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="SQuAD RAG Chatbot Demo", page_icon="", layout="wide")
st.title("SQuAD RAG Chatbot Demo")
st.caption("Powered by LangChain + ChromaDB")

# ── Session state init ─────────────────────────────────────────────────────────

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "ingested" not in st.session_state:
    st.session_state.ingested = False

if "generating" not in st.session_state:
    st.session_state.generating = False

if "messages" not in st.session_state:
    st.session_state.messages = []  # [{role, content, contexts, sources}]

if "last_contexts" not in st.session_state:
    st.session_state.last_contexts = []

if "last_sources" not in st.session_state:
    st.session_state.last_sources = []


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("System Status")
    
    # Initialize count in session state if not present
    if "db_count" not in st.session_state:
        st.session_state.db_count = None
    if "db_error" not in st.session_state:
        st.session_state.db_error = None

    # Manual Fetch Button
    if st.button("Fetch Database Status", use_container_width=True, disabled=st.session_state.generating):
        try:
            health_resp = httpx.get(f"{BACKEND_URL}/health", timeout=10.0).json()
            if health_resp.get("db_connected"):
                st.session_state.db_count = health_resp.get("document_count", 0)
                st.session_state.db_error = None
            else:
                st.session_state.db_error = health_resp.get("detail", "Unknown Database Error")
        except Exception as e:
            st.session_state.db_error = f"Connection failed: {str(e)}"

    # Display Status based on the last fetch
    if st.session_state.db_error:
        st.error(st.session_state.db_error)
    elif st.session_state.db_count is not None:
        if st.session_state.db_count > 0:
            st.success(f"Database: {st.session_state.db_count} paragraphs")
        else:
            st.info("Database: Empty (Ready for ingest)")
    else:
        st.caption("Click the button above to check backend status.")

    st.divider()

    st.header("Setup")
    # The slider becomes disabled once ingested is True
    num_samples = st.slider(
        "SQuAD samples to ingest", 
        100, 1000, 500, step=100, 
        disabled=st.session_state.ingested
    )
    
    # The button becomes disabled once ingested is True
    if st.button(
        "Ingest SQuAD into ChromaDB", 
        use_container_width=True, 
        disabled=st.session_state.ingested
    ):
        with st.spinner("Ingesting..."):
            try:
                # FIRST: Reset the database
                reset_req = httpx.post(f"{BACKEND_URL}/reset_db", timeout=20)
                
                if reset_req.status_code == 200:
                    resp = httpx.post(
                        f"{BACKEND_URL}/ingest",
                        json={"num_samples": num_samples},
                        timeout=120,
                    )
                    if resp.status_code == 200:
                        # Set the flag to lock the UI
                        st.session_state.ingested = True
                        st.success(f"{resp.json()} paragraphs ingested.")
                        st.rerun() # Rerun to apply the 'disabled' state immediately
                    else:
                        st.error(f"Ingest failed: {resp.text}")
            except Exception as e:
                st.error(f"Connection error: {e}")

    if st.session_state.ingested:
        st.success("Database is populated.")

    st.divider()

    # RAGAS Evaluation Section
    st.header("RAGAS Evaluation")
    num_eval_questions = st.slider("Questions to evaluate", 1, 5, 3, step=1, disabled=st.session_state.generating)
    if st.button("Run evaluation", use_container_width=True, disabled=st.session_state.generating):
        with st.spinner("Running pipeline + scoring..."):
            resp = httpx.post(
                f"{BACKEND_URL}/evaluate",
                json={"num_questions": num_eval_questions},
                timeout=700,
            )
        if resp.status_code == 200:
            scores = resp.json()
            st.subheader("Scores")
            cp = scores.get("context_precision")
            st.metric("Context Precision", f"{cp:.2%}" if cp is not None else "N/A")
        else:
            st.error(f"Evaluation failed: {resp.text}")

    st.divider()
    st.caption(f"Session: `{st.session_state.session_id[:8]}...`")


# ── Chat layout ────────────────────────────────────────────────────────────────
def lock_ui():
    st.session_state.generating = True
    
chat_col, context_col = st.columns([3, 2])

with chat_col:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # REMOVE 'on_submit=lock_ui' and the immediate 'st.rerun()'
    if prompt := st.chat_input("Ask anything about the SQuAD corpus...", disabled=st.session_state.generating):
        # 1. Add to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        # 2. Set generating flag
        st.session_state.generating = True
        # 3. Rerun once to show the user message and spinner
        st.rerun()

# This block handles the API call ONLY when we are in 'generating' state
if st.session_state.generating:
    last_prompt = st.session_state.messages[-1]["content"]
    
    with chat_col:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Use a fresh client for every request to avoid pooling hangs
                    with httpx.Client(timeout=120.0) as client:
                        resp = client.post(
                            f"{BACKEND_URL}/query",
                            json={
                                "session_id": st.session_state.session_id,
                                "question": last_prompt,
                            }
                        )
                    if resp.status_code == 200:
                        data = resp.json()
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": data["answer"],
                            "contexts": data["contexts"],
                            "sources": data["sources"]
                        })
                        st.session_state.last_contexts = data["contexts"]
                        st.session_state.last_sources = data["sources"]
                    else:
                        st.error(f"Backend Error: {resp.text}")
                except Exception as e:
                    st.error(f"Request failed: {e}")
                finally:
                    # IMPORTANT: Reset flag and rerun to unlock the UI
                    st.session_state.generating = False
                    st.rerun()

with context_col:
    st.subheader("Context History")
    
    # Filter only for assistant messages that have context attached
    assistant_messages = [m for m in st.session_state.messages if m["role"] == "assistant" and "contexts" in m]
    
    if not assistant_messages:
        st.caption("Context will appear here once you ask a question.")
    else:
        # Loop through messages in reverse to show the newest at the top
        for msg_idx, msg in enumerate(reversed(assistant_messages)):
            # Find the corresponding human question (it's the message right before this one)
            # Since we reversed assistant_messages, we index carefully
            display_idx = len(assistant_messages) - msg_idx
            
            st.markdown(f"#### Response {display_idx}")
            
            for i, (chunk, source) in enumerate(zip(msg["contexts"], msg["sources"])):
                # unique key is needed because we are rendering many expanders
                with st.expander(f"R{display_idx} | Chunk {i+1} · {source}", expanded=(msg_idx == 0)):
                    st.write(chunk)
