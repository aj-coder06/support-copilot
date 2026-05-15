import streamlit as st
import json

from src.utils.data_loader import load_faq, load_policies
from src.utils.chunker import chunk_text
from src.rag.vector_store import VectorStore
from src.rag.rag_pipeline import RAGPipeline
from src.intent.intent_classifier import IntentClassifier
from src.api.router import SupportRouter


# -----------------------------
# LOAD SYSTEM (same as test file)
# -----------------------------
@st.cache_resource
def load_system():
    # Load KB
    faq = load_faq("data/knowledge_base/faq.json")
    policies = load_policies("data/knowledge_base/policies.json")

    chunks = []
    for text in faq:
        chunks.append(text)

    for text in policies:
        chunks.append(text)

    # Vector store
    vs = VectorStore()
    embeddings = vs.create_embeddings(chunks)
    vs.build_index(embeddings)

    # Intent model
    with open("data/queries/sample_queries.json") as f:
        data = json.load(f)

    texts = [d["query"] for d in data]
    labels = [d["intent"] for d in data]

    clf = IntentClassifier()
    clf.train(texts, labels)

    # Pipeline
    rag = RAGPipeline(vs)
    router = SupportRouter(rag, clf)

    return router


router = load_system()

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Support Copilot", page_icon="🤖")

st.title("🤖 Customer Support Copilot")
st.write("Ask your query below:")

query = st.text_input("Enter your question:")

if st.button("Submit"):
    if query:
        result = router.handle_query(query)

        st.write(f"**Intent:** {result['intent']}")
        st.write(f"**Confidence:** {round(result['confidence'], 2)}")

        if result["action"] == "resolve":
            st.success(result["answer"])

            # Feedback buttons
            col1, col2 = st.columns(2)

            with col1:
                if st.button("👍 Correct"):
                    router.submit_feedback(query, result["answer"], "correct")
                    st.success("Feedback saved!")

            with col2:
                if st.button("👎 Incorrect"):
                    router.submit_feedback(query, result["answer"], "incorrect")
                    st.warning("Feedback saved!")

        else:
            st.error(result["message"])