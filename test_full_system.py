from src.utils.data_loader import load_faq, load_policies
from src.utils.chunker import chunk_text
from src.rag.vector_store import VectorStore
from src.rag.rag_pipeline import RAGPipeline
from src.intent.intent_classifier import IntentClassifier
from src.api.router import SupportRouter

import json

# -----------------------------
# 1. LOAD KNOWLEDGE BASE
# -----------------------------
faq = load_faq("data/knowledge_base/faq.json")
policies = load_policies("data/knowledge_base/policies.json")

chunks = []

for text in faq:
    chunks.append(text)

for text in policies:
    chunks.append(text)

# -----------------------------
# 2. BUILD VECTOR STORE
# -----------------------------
vs = VectorStore()
embeddings = vs.create_embeddings(chunks)
vs.build_index(embeddings)

# -----------------------------
# 3. LOAD & TRAIN INTENT MODEL
# -----------------------------
with open("data/queries/sample_queries.json") as f:
    data = json.load(f)

texts = [d["query"] for d in data]
labels = [d["intent"] for d in data]

clf = IntentClassifier()
clf.train(texts, labels)

# -----------------------------
# 4. INITIALIZE SYSTEM
# -----------------------------
rag = RAGPipeline(vs)
router = SupportRouter(rag, clf)

# -----------------------------
# 5. TEST QUERIES
# -----------------------------
queries = [
    "refund not received",
    "app keeps crashing",
    "how to contact support",
    "i forgot my password",
    "random unknown issue"
]

for q in queries:
    print("\nQuery:", q)
    result = router.handle_query(q)
    print("Result:", result)

    # --- ADD FEEDBACK HERE ---
    if result["action"] == "resolve":
        router.submit_feedback(
            query=q,
            answer=result["answer"],
            feedback="correct"   # you can change to "incorrect" for testing
        )