# Setting up dependencies
import os
import time
import math
import uuid
from datasets import Dataset
from ragas import evaluate
from ragas.run_config import RunConfig
from langchain_openai import ChatOpenAI
from ragas.metrics import (context_recall,
                           context_precision)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_huggingface import HuggingFaceEmbeddings

# Getting the query function from the retriever module
from rag_pipeline.retriever import Session_Manager

_eval_manager = Session_Manager(k=1)

def run_evaluation(questions: list[str], ground_truths: list[str]) -> dict:
    """
    **Purpose**
        Run questions through the pipeline and score with RAGAS.

    **Parameters**
        - questions: A list of questions to evaluate.
        - ground_truths: A list of corresponding ground truth answers for the questions.

    **Returns**
        - resuts: A dictionary containing the following RAGAS evaluation scores.
            - context_precision: Score indicating the proportion of retrieved contexts used in the answer that were relevant.

    **Developer Notes**
        The results only have context_precision for now since we are using the student subscription
        for Azure. This means that we don't have guarenteed resources and generation can sometimes take
        several minutes. By limiting the number of metrics, we can reduce timeouts.
    """
    # Initialize lists to store results for RAGAS evaluation
    all_questions, all_answers, all_contexts, all_ground_truths = [], [], [], []

    # Run each question through the pipeline and collect results
    for question, ground_truth in zip(questions, ground_truths):

        # Create a throwaway session ID for evaluation
        current_session_id = f"eval-{uuid.uuid4().hex[:8]}"

        # Generate a response from the model
        result = _eval_manager.query(session_id=current_session_id, question=question)
        all_questions.append(question)
        all_answers.append(result["answer"])
        all_contexts.append(result["contexts"])
        all_ground_truths.append(ground_truth)

        # Give the API a 15-second break between calls
        time.sleep(5)

    # Create a Hugging Face Dataset for RAGAS evaluation
    eval_dataset = Dataset.from_dict({"question": all_questions,
                                      "answer": all_answers,
                                      "contexts": all_contexts,
                                      "ground_truth": all_ground_truths})

    # Initialize the LLM and embeddings for RAGAS evaluation
    base_llm = ChatOpenAI(base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
                          api_key=os.getenv("AZURE_OPENAI_API_KEY"),
                          model=os.getenv("AZURE_DEPLOYMENT_NAME"),
                          timeout=60.0,
                          max_tokens=40)
    llm = LangchainLLMWrapper(base_llm)

    hf_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    embeddings = LangchainEmbeddingsWrapper(hf_embeddings)

    # Run the evaluation and collect scores
    scores = evaluate(dataset=eval_dataset,
                      metrics=[context_precision],
                      llm=llm,
                      embeddings=embeddings,
                      run_config=RunConfig(max_retries=10, timeout=30, max_workers=1))
    
    cp_score = None  # default in case anything fails

    try:
        val = scores["context_precision"]
        if isinstance(val, list):
            clean_vals = [v for v in val if v is not None and not isinstance(v, str) and not math.isnan(float(v))]
            cp_score = round(sum(clean_vals) / len(clean_vals), 4) if clean_vals else None

        elif val is None:
            cp_score = None

        else:
            try:
                cp_score = None if math.isnan(float(val)) else round(float(val), 4)
            except (TypeError, ValueError):
                cp_score = None

    except Exception as e:
        print(f"Error processing scores: {e}")

    results = {"context_precision": cp_score,
               "num_questions": len(questions)}

    return results