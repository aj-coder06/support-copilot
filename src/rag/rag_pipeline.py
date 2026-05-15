from src.rag.vector_store import VectorStore
from src.rag.local_llm import LocalLLM


class RAGPipeline:
    def __init__(self, vector_store):
        self.vs = vector_store
        self.llm = LocalLLM(model="llama3.2:1b")

    def extract_answer(self, query, contexts):
        stopwords = {"i", "want", "a", "the", "is", "to", "for", "of", "and", "my"}

        query_words = [
            w for w in query.lower().split()
            if w not in stopwords
        ]

        scored = []

        for context in contexts:
            # split and normalize
            sentences = [s.strip() for s in context.split(".") if s.strip()]

            for s in sentences:
                s_clean = s.strip()
                s_lower = s_clean.lower()

                # 🔴 HARD FILTER: remove question-like fragments early
                if "?" in s_clean:
                    parts = s.split("?", 1)
                    if len(parts) > 1:
                        s = parts[1].strip()

                # remove labels like "Refund Policy:"
                if ":" in s_clean:
                    left, right = s_clean.split(":", 1)
                    s_clean = right.strip() if right.strip() else left.strip()
                    s_lower = s_clean.lower()

                # keyword overlap score
                score = sum(1 for w in query_words if w in s_lower)

                if score > 0:
                    scored.append((score, s_clean))

        # fallback
        if not scored:
            return contexts[0]

        # sort by relevance
        scored.sort(key=lambda x: x[0], reverse=True)

        # deduplicate + preserve order
        seen = set()
        final = []
        for _, s in scored:
            norm = " ".join(s.lower().split())
            if norm not in seen:
                seen.add(norm)
                final.append(s)

        # keep top 2 only
        final = final[:2]

        return ". ".join(final)

    def refine_with_llm(self, extracted_text):
        """
        Optional LLM refinement (safe formatting only).
        You can disable this if needed.
        """
        prompt = f"""
You are a text formatter.

TASK:
- Fix grammar and clarity ONLY
- Do NOT add any new information
- Do NOT remove any information
- Keep meaning EXACTLY same
- If no improvement needed, return as-is

TEXT:
{extracted_text}

OUTPUT:
"""
        return self.llm.generate(prompt)

    def generate_response(self, query):
        """
        Full pipeline:
        1. Retrieve context (RAG)
        2. Extract grounded answer
        3. Optionally refine with LLM
        """
        contexts = self.vs.search(query, top_k=1)

        extracted = self.extract_answer(query, contexts)

        # For maximum stability, you can return extracted directly:
        # return extracted

        return extracted
        # return self.refine_with_llm(extracted)