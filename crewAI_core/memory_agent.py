from crewai.tools import BaseTool
from typing import Any
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models

# --- Minimal, strict BaseTool subclass for CrewAI ---
from utils.embedding import EmbeddingService

class CrewMemoryRetrievalTool(BaseTool):
    name: str = "get_memories"
    description: str = "Retrieve user memories based on semantic similarity to query. Input format: 'user_id, query'"
    vector_size: int = 1024
    collection_name: str = "user_memories"
    client: Any = None

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, vector_size=1024, collection_name="user_memories"):
        super().__init__()
        object.__setattr__(self, 'vector_size', vector_size)
        object.__setattr__(self, 'collection_name', collection_name)
        object.__setattr__(self, 'client', QdrantClient("localhost", port=6333))
        self._ensure_collection_exists()


    def _ensure_collection_exists(self):
        collections = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)
        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(size=self.vector_size, distance=models.Distance.COSINE)
            )


    def add_memory(self, user_id: str, text: str):
        """Embed and store a new memory for the user."""
        embedder = EmbeddingService()
        embedding = embedder.embed_query(text)
        print(f"[DEBUG] Storing memory for user '{user_id}':")
        print(f"  Text: {text}")
        print(f"  Embedding (first 5 dims): {embedding[:5]}")
        # Use timestamp or random int for unique id
        import time
        point_id = int(time.time() * 1e6)
        point = models.PointStruct(
            id=point_id,
            payload={"user_id": user_id, "content": text},
            vector=embedding.tolist()
        )
        self.client.upsert(
            collection_name=self.collection_name,
            points=[point]
        )

    def retrieve_memories(self, embedding: np.ndarray, user_id: str = None, top_k: int = 3):
        hits = self.client.search(
            collection_name=self.collection_name,
            query_vector=embedding.tolist(),
            query_filter=models.Filter(
                must=[models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))]
            ),
            limit=top_k
        )
        memories = []
        for hit in hits:
            content = hit.payload.get("content", "")
            score = hit.score if hit.score is not None else 0.0
            memories.append(f"{content} (score: {score:.2f})")
        return "\n".join(memories) if memories else "No relevant memories found."

    def _run(self, query: str) -> str:
        print(f"[MemoryTool._run] Raw input: {query}")
        # Parse 'user_id, query'
        parts = query.split(',', 1)
        user_id = parts[0].strip() if len(parts) > 0 else "ravi"
        search_query = parts[1].strip() if len(parts) > 1 else ""
        print(f"[MemoryTool._run] Parsed user_id: '{user_id}'")
        print(f"[MemoryTool._run] Parsed query: '{search_query}'")
        # Centralized embedding generation
        embedder = EmbeddingService()
        embedding = embedder.embed_query(search_query)
        result = self.retrieve_memories(embedding, user_id=user_id, top_k=3)
        status = "success" if result and "No relevant memories found" not in result else "empty"
        return {
            "agent": "memory",
            "status": status,
            "result": result,
            "details": {}
        }

# --- Agent definition (no LLM, no delegation, tool-driven only) ---
from crewai import Agent

class DummyLLM:
    def call(self, *args, **kwargs):
        return "No LLM used."

memory_agent = Agent(
    role="Memory Retriever",
    goal="Retrieve relevant user memories based on the query",
    backstory="I specialize in searching the user's semantic memory store for relevant information.",
    tools=[CrewMemoryRetrievalTool()],
    verbose=True,
    llm=DummyLLM(),  # Use dummy LLM to suppress all LLM calls
    allow_llm=False
)