# RAG Pipeline README
**Project**: SQuAD Bot - Conversational RAG Pipeline & Evaluation Framework<br>
**Contributors**: Raymond Gu<br>

## Introduction
This project implements a conversational Retrieval-Augmented Generation (RAG) system that combines vector similarity search with large language models to answer questions using external knowledge. The pipeline uses ChromaDB for document storage and retrieval, Azure OpenAI for language generation, and RAGAS (Retrieval Augmented Generation Assessment) for evaluation.<br>

Rather than treating each query independently, the system is designed to handle multi-turn conversations while maintaining context across exchanges. This allows for more natural and contextually aware responses over the course of a conversation.<br>

For demonstration purposes, the system is populated with data from the SQuAD (Stanford Question Answering Dataset) validation split, which provides high-quality question-answer pairs based on Wikipedia articles. The architecture is modular and can be adapted to work with custom document collections for domain-specific applications.

## How To Set Up Project
This project uses Docker Compose to orchestrate three services:
1. ChromaDB for vector storage
2. FastAPI backend for the RAG pipeline
3. Streamlit frontend for the user interface

### | Prerequisites
This project assumes that you have the following:
- Docker and Docker Compose installed on your system
- Azure OpenAI API credentials

### | LLM Setup
For this project, I used `Phi-4-mini-instruct` via Microsoft Azure OpenAI for generation and scoring. The main reason why I chose to use this model was because its an inexpensive model allowed in student Azure subscription regions. To run this project, you'll need to obtain an API key.<br>

1. Navigate to the search bar and search for "Foundry resource".
2. Create a Foundry resource and go to the "Foundry portal".
3. Navigate to "Model catalog" and search for "Phi-4-mini-instruct".
4. Go to "Existing Deployments” and click “Create a Deployment”.
    - For `deployment_name`, make sure to name it “SQuAD_Bot”.
4. After it's deployed, copy the key and put it in the `.env` file.`

### | Running the Application
To run the application locally, you can use the following command:
```
$ docker-compose up --build
```

This command will do the following:
- Build all three container images
- Start ChromaDB (port 8001), Backend (port 8000), and Frontend (port 8501)
- Set up the internal Docker network for container communication

## Project Architecture
This project consists of three-tier microservices, with each component running in its own Docker container:

<table cellpadding="8" border="1">
  <tr>
    <th>Service</th>
    <th>Technology</th>
    <th>Port</th>
    <th>Purpose</th>
  </tr>
  <tr>
    <td>Frontend</td>
    <td>Streamlit</td>
    <td>8501</td>
    <td>Web-based chat interface for user interaction and conversation management</td>
  </tr>
  <tr>
    <td>Backend</td>
    <td>FastAPI</td>
    <td>8000</td>
    <td>REST API handling RAG pipeline logic, session management, and LLM orchestration</td>
  </tr>
  <tr>
    <td>ChromaDB</td>
    <td>ChromaDB</td>
    <td>8001</td>
    <td>Vector database for document embeddings and similarity search</td>
  </tr>
</table>

### | Backend Module Structure
The backend contains three core modules for the RAG pipeline:

<table cellpadding="8" border="1">
  <tr>
    <th>Module</th>
    <th>File</th>
    <th>Purpose</th>
  </tr>
  <tr>
    <td>Ingestion</td>
    <td>ingest.py</td>
    <td>Loads documents from SQuAD, creates embeddings, and stores them in ChromaDB</td>
  </tr>
  <tr>
    <td>Retrieval</td>
    <td>retriever.py</td>
    <td>Manages conversational sessions, retrieves relevant documents, and generates responses</td>
  </tr>
  <tr>
    <td>Evaluation</td>
    <td>evaluate.py</td>
    <td>Runs RAGAS evaluation metrics to assess retrieval quality and answer accuracy</td>
  </tr>
</table>

## SQuAD Dataset
The Stanford Question Answering Dataset (SQuAD) is a reading comprehension dataset consisting of questions posed on Wikipedia articles. Each entry contains:

- **Context**: A paragraph from a Wikipedia article.
- **Question**: A question about the context.
- **Answer**: The correct answer extracted from the context.
- **Title**: The Wikipedia article title.

**Note**: For this project, I only used the validation set, which consists of ~10,000 examples. This was done to keep demonstration times reasonable.

## Data Ingestion Pipeline
The `ingest_squad()` function handles the ingestion workflow:
- **Load Dataset**: Retrieves the SQuAD validation split using HuggingFace's datasets library.
- **Deduplicate Contexts**: Since multiple questions can reference the same paragraph, the function tracks unique contexts to avoid redundant storage.
- **Create Documents**: Each unique paragraph is converted into a LangChain Document object with metadata (article title).
- **Generate Embeddings**: HuggingFace's all-MiniLM-L6-v2 model creates vector embeddings for each document.
- **Store in ChromaDB**: Embeddings and documents are persisted in the configured ChromaDB collection.

**Note**: The original SQuAD dataset provides only paragraph-level granularity without full document structure. This made it difficult to implement other chunking strategies to preserve context across boundaries. For example, techniques like overlapping chunks or hierarchical retrieval could've improved context preservation.

## Retrieval and Generation Pipeline

### | Session Management
The `Session_Manager` class implements conversational RAG by maintaining per-session state. Unlike stateless RAG systems that treat each query independently, this approach provides history to the LLM for contextually aware responses and allows follow-up questions that reference previous exchanges.<br>

Sessions are stored in memory and identified by unique session IDs. This design allows the same backend to serve multiple users or conversation threads simultaneously.

### | Query Processing Pipeline
When a query is submitted through `Session_Manager.query()`, the following steps occur:

1. **Session Creation**: If the session ID doesn't exist, a new session is initialized with empty history.
2. **Document Retrieval**: The system performs similarity search on the ChromaDB vectorstore.
    - User's question is embedded using the same model (all-MiniLM-L6-v2)
    - Top-k most similar documents are retrieved (default k=2)
    - Retrieval time is logged for performance monitoring
3. **Prompt Construction**: The system builds a structured prompt containing:
    - Retrieved document contexts
    - Previous conversation history (all Q&A pairs from the session)
    - Current user question
4. **LLM Generation**: Azure OpenAI generates a response based on the prompt.
    - Generation time is logged for performance monitoring
5. **History Update**: The question-answer pair is appended to session history for future queries.
6. **Response Return**: The system returns:
    - Generated answer
    - Retrieved contexts (for inspection/debugging)
    - Source article titles
    - Current conversation length

**Note**: The current implementation uses a simple concatenation approach for context and history. More sophisticated techniques could include compression (summarizing old conversations), relevance filtering (only including relevant history), etc.

## Evaluation with RAGAS
RAGAS (Retrieval Augmented Generation Assessment) is a framework specifically designed for evaluating RAG systems. Traditional NLP metrics like BLEU or ROUGE are insufficient for RAG because they only measure surface-level text similarity, not whether:

- The retrieved documents were actually relevant
- The generated answer correctly used the retrieved information
- The answer is faithful to the source material

RAGAS provides specialized metrics that evaluate both the retrieval and generation components of a RAG pipeline.

### | Evaluation Metrics
This project currently uses `context_precision`, which measures the proportion of retrieved contexts that were actually relevant to answering the question. The metric is calculated by:

- Examining which retrieved documents contributed to the final answer
- Computing the ratio of relevant documents to total retrieved documents
- Penalizing systems that retrieve many irrelevant documents

**Note**: The evaluation is limited due to Azure student subscription constraints:
- **Single Metric Only**: Only context_precision is computed (not context_recall, faithfulness, or answer_relevance) to reduce the number of LLM calls required.
- **Reduced Retrieval**: k=1 document retrieval during evaluation (vs k=2 in production) to minimize API usage.
- **Short Responses**: max_tokens=40 to reduce generation time and token consumption.

### | Evaluation Pipeline
The `run_evaluation()` function orchestrates the evaluation workflow:

1. **Query Generation**: Each test question is processed through the RAG pipeline
    - Uses throwaway session IDs (no history accumulation)
    - Uses k=1 document retrieval (instead of the default k=2) to minimize API calls and stay within Azure student subscription rate limits
    - Collects answers, contexts, and ground truth for each question
    - Implements 5-second delays between calls to respect rate limits

2. **Dataset Creation**: Results are formatted into a HuggingFace Dataset with columns:

    - **question**: The input query
    - **answer**: The generated response
    - **contexts**: Retrieved document chunks
    - **ground_truth**: The correct answer from SQuAD

3. **RAGAS Scoring**: The evaluation framework:
    - Uses the same Azure OpenAI model for evaluation
    - Employs HuggingFace embeddings for semantic similarity
    - Computes metrics with configurable retry and timeout policies
    - Handles edge cases (NaN values, None results, type mismatches)
    - Limited to short responses (max_tokens=40) to reduce evaluation time and token usage

4. **Results Processing**: Scores are aggregated and cleaned:
    - Filters out invalid values (NaN, None, non-numeric)
    - Computes mean score across all samples
    - Returns formatted results with metadata

