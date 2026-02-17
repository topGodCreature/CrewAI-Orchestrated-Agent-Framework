# Retrieves relevant factual chunks from FAISS RAG index

from crewai.tools import BaseTool
from typing import Any
import os
import json
from utils.embedding import EmbeddingService
import numpy as np
import faiss

# --- Minimal Knowledge Retrieval Tool using arXiv RAG index ---
from pydantic import Field, PrivateAttr

class KnowledgeRetrievalTool(BaseTool):
    name: str = "knowledge_retrieval"
    description: str = "Retrieve relevant AI research papers from the arXiv knowledge base. Input: 'user question'"
    top_k: int = Field(3, description="Number of top results to return after reranking.")

    model_config = {
        "arbitrary_types_allowed": True
    }
    _embedder = PrivateAttr()
    _index = PrivateAttr()
    _chunks = PrivateAttr()
    _chunks_file = PrivateAttr()
    _index_file = PrivateAttr()

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self._chunks_file = os.path.join(base_dir, '../rag/data/arxiv_chunks.json')
        self._index_file = os.path.join(base_dir, '../rag/data/arxiv_index.faiss')
        self._embedder = EmbeddingService()  # Used for possible batch/utility, but not for query embedding
        with open(self._chunks_file, 'r') as f:
            self._chunks = json.load(f)
        self._index = faiss.read_index(self._index_file)
        print(f"[KnowledgeAgent] FAISS index: {self._index.d} dims loaded.")
        if self._index.d != 1024:
            raise ValueError(f"FAISS index dimension {self._index.d} does not match centralized embedding dimension 1024. Please rebuild the index using the centralized embedding service.")

    def _run(self, query: str) -> str:
        print(f"[KnowledgeTool._run] Raw input: {query}")
        # embedding: precomputed embedding for the query (shape: (1, dim))
        # Generate embedding from query
        embedder = EmbeddingService()
        embedding = embedder.embed_query(query)
        if embedding.ndim == 1:
            embedding = np.expand_dims(embedding, axis=0)
        D, I = self._index.search(embedding, 10)
        candidates = [self._chunks[i] for i in I[0]]
        # Rerank with cross-encoder
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            return "CrossEncoder not installed. Please run: pip install cross-encoder"
        cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        pairs = [(query, c['title'] + ' ' + c['abstract']) for c in candidates]
        scores = cross_encoder.predict(pairs)
        reranked = [c for _, c in sorted(zip(scores, candidates), reverse=True)]
        results = reranked[:self.top_k]
        lines = [f"Top {self.top_k} relevant AI papers (reranked):"]
        for res in results:
            lines.append(f"- {res['title']} (Published: {res['published_date']})\n  {res['abstract']}\n  URL: {res['url']}")
        result = "\n\n".join(lines)
        return {
            "agent": "knowledge",
            "status": "success" if results else "empty",
            "result": result,
            "details": {"top_k": self.top_k}
        }

# --- CrewAI Agent definition ---
from crewai import Agent

knowledge_agent = Agent(
    role="Knowledge Retriever",
    goal="Retrieve relevant AI research papers and factual knowledge from the arXiv knowledge base.",
    backstory="I specialize in searching the latest AI research to answer user questions with up-to-date, factual information.",
    tools=[KnowledgeRetrievalTool()],
    verbose=True,
    llm=None,
    allow_llm=False
)
