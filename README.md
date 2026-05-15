# Autonomous Customer Support Copilot

## Overview
An AI-powered support system that answers customer queries using Retrieval Augmented Generation (RAG), detects intent, and escalates complex issues. Includes logging, metrics, and a feedback loop.

## Features
- RAG with FAISS + sentence-transformers
- Hybrid intent detection (ML + rule-based)
- Auto-escalation based on confidence
- Logging and metrics (resolution rate)
- Feedback loop for continuous improvement
- Streamlit UI for live demo

## Project Structure
support_copilot/<br>
├── app.py<br>
├── test_full_system.py<br>
├── analyze_logs.py<br>
├── requirements.txt<br>
├── README.md<br>
├── data/<br>
│ ├── knowledge_base/<br>
│ │ ├── faq.json<br>
│ │ ├── policies.json<br>
│ ├── queries/<br>
│ │ ├── sample_queries.json<br>
├── logs/<br>
│ ├── interactions.json<br>
│ ├── feedback.json<br>
├── src/<br>
│ ├── rag/<br>
│ ├── intent/<br>
│ ├── api/<br>
│ ├── utils/<br>


## Setup Instructions

### 1. Create Virtual Environment
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the UI
```bash
streamlit run app.py
```

### 4. Run Backend Test
```bash
python test_full_system.py
```

## Example Queries
- refund not received
- app keeps crashing
- how to contact support
- i forgot my password
- random unknown issue

## Architecture
User Query → Intent Detection → RAG Retrieval → Answer Extraction → Decision Engine → Logging

## Results
- ~80% automated resolution rate
- Safe escalation for unknown queries

## Limitations
- Small dataset
- No real-time retraining
- Simple keyword-based ranking

## Future Improvements
- Larger knowledge base
- Better embeddings
- Chat memory
- API deployment

## Notes

If FAISS installation fails:

```bash
pip install faiss-cpu --no-cache-dir
```

### Author - Arnav Jain



# Project Report: Autonomous Customer Support Copilot

## Objective
To build an AI-based system that automates customer support using RAG and intelligent routing.

## Modules
1. NLP + LLM Integration
2. Intent Detection & Routing
3. RAG Pipeline
4. Feedback Learning Loop
5. Logging & Metrics

## Methodology
- Knowledge base stored as structured JSON
- Sentence embeddings generated using sentence-transformers
- FAISS used for similarity search
- Intent classification using TF-IDF + Logistic Regression + rules
- Deterministic answer extraction to avoid hallucination

## Workflow
1. User query received
2. Intent classified
3. Relevant documents retrieved (RAG)
4. Answer extracted
5. Decision: resolve or escalate
6. Log stored
7. Feedback collected

## Results
- Resolution Rate: ~80%
- Escalation ensures safety
- System handles billing, account, technical, and general queries

## Conclusion
The system successfully demonstrates an autonomous support assistant capable of reducing manual workload.

## Future Scope
- Continuous learning from feedback
- Deployment as API
- UI improvements