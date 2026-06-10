from typing import List, Dict, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss


class RetrievalModule:
    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.encoder = SentenceTransformer(embedding_model)
        self.embedding_dim = self.encoder.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.documents: List[Dict] = []

    def add_documents(self, documents: List[Dict[str, str]]):
        texts = [doc["text"] for doc in documents]
        embeddings = self.encoder.encode(texts, convert_to_numpy=True)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.documents.extend(documents)

    def search(self, query: str, k: int = 5) -> List[Dict]:
        query_embedding = self.encoder.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        distances, indices = self.index.search(query_embedding, k)
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.documents) and idx >= 0:
                doc = self.documents[idx]
                results.append({
                    "text": doc["text"],
                    "source": doc.get("source", "unknown"),
                    "credibility_score": doc.get("credibility_score", 0.5),
                    "date": doc.get("date", ""),
                    "distance": float(distances[0][i]),
                })
        return results

    def multi_source_retrieval(self, query: str, k: int = 5) -> List[Dict]:
        results = self.search(query, k=k * 2)
        sources = {}
        for r in results:
            source = r["source"]
            if source not in sources:
                sources[source] = []
            sources[source].append(r)

        selected = []
        for source, docs in sources.items():
            selected.extend(docs[:2])

        selected.sort(key=lambda x: x.get("credibility_score", 0), reverse=True)
        return selected[:k]


class SourceCredibilityScorer:
    def __init__(self):
        self.trusted_domains = {
            "reuters.com": 0.95,
            "apnews.com": 0.93,
            "bbc.com": 0.90,
            "bbc.co.uk": 0.90,
            "nytimes.com": 0.88,
            "theguardian.com": 0.85,
            "washingtonpost.com": 0.87,
            "economist.com": 0.90,
            "nature.com": 0.98,
            "science.org": 0.97,
        }

    def score_source(self, url: str) -> float:
        for domain, score in self.trusted_domains.items():
            if domain in url:
                return score
        return 0.3

    def score_document(self, doc: Dict) -> float:
        base_score = self.score_source(doc.get("source", ""))
        freshness = self._freshness_score(doc.get("date", ""))
        return base_score * 0.7 + freshness * 0.3

    def _freshness_score(self, date_str: str) -> float:
        if not date_str:
            return 0.5
        try:
            from datetime import datetime, timezone
            doc_date = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
            now = datetime.now(timezone.utc)
            days_old = (now - doc_date).days
            return max(0.0, 1.0 - days_old / 365)
        except:
            return 0.5
