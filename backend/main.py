# Setting up dependencies
from dotenv import load_dotenv
from datasets import load_dataset
from fastapi import FastAPI, HTTPException

# Getting the request models
from models.request.ingest_request import IngestRequest
from models.request.query_request import QueryRequest
from models.request.evaluate_request import EvaluateRequest

# Getting the response models
from models.response.query_response import QueryResponse
from models.response.evaluate_response import EvaluateResponse

# Importing the retriever and evaluation modules
from rag_pipeline import evaluate as eval_module
from rag_pipeline.retriever import Session_Manager
from rag_pipeline.ingest import reset_database, get_vectorstore


session_manager = Session_Manager()

load_dotenv()

app = FastAPI(title="SQuAD Bot",
              description="RAG chatbot over SQuAD with RAGAS evaluation",)

@app.get("/health")
def health():
    try:
        vectorstore = get_vectorstore()
        count = vectorstore._collection.count()
        return {
            "status": "ok",
            "db_connected": True,
            "document_count": count
        }
    except Exception as e:
        return {
            "status": "error",
            "db_connected": False,
            "detail": str(e)
        }

@app.post("/reset_db")
def reset_db():
    try:
        reset_database()
        return {"status": "success", "message": "Database cleared"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest")
def ingest(req: IngestRequest):
    try:
        from rag_pipeline.ingest import ingest_squad
        result = ingest_squad(num_samples=req.num_samples)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    result = session_manager.query(session_id=req.session_id, question=req.question)
    return result

@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    session_manager.clear_session(session_id)
    return {"cleared": session_id}

@app.post("/evaluate", response_model=EvaluateResponse)
def evaluate(req: EvaluateRequest):
    try:
        dataset = load_dataset(
            "rajpurkar/squad",
            split=f"validation[:{req.num_questions}]"
        )
        questions = [row["question"] for row in dataset]
        ground_truths = [row["answers"]["text"][0] for row in dataset]
        scores = eval_module.run_evaluation(questions, ground_truths)
        return scores
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
