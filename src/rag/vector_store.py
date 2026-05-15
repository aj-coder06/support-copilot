import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class VectorStore:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = None
        self.texts = []

    def create_embeddings(self, texts):
        self.texts = texts
        embeddings = self.model.encode(texts)
        return np.array(embeddings).astype('float32')

    def build_index(self, embeddings):
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)

    def search(self, query, top_k=3):
        # Step 1: get candidates from FAISS
        query_vec = self.model.encode([query]).astype('float32')
        distances, indices = self.index.search(query_vec, top_k)

        candidates = [self.texts[i] for i in indices[0]]

        # Step 2: simple re-ranking using keyword overlap
        query_words = set(query.lower().split())

        def score(text):
            text_words = set(text.lower().split())
            return len(query_words & text_words)

        # sort candidates by overlap score (desc)
        ranked = sorted(candidates, key=score, reverse=True)

        # Step 3: return best + optionally keep list
        return ranked