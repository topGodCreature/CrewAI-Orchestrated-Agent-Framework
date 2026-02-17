# SemanticParser: Classifies input query to agent/tool using FAISS index and intent metadata

import json
import faiss
import numpy as np

class SemanticParser:
    """
    Classifies which agent/tool to use for a user query using embedding similarity search.
    Uses pre-built FAISS index and intent metadata.
    """
    def __init__(self, index_path, metadata_path):
        self.index = faiss.read_index(index_path)
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        print(f"[SemanticParser] Loaded {self.index.ntotal} intents.")

    def parse_query(self, context):
        """
        Args:
            context: PipelineContext with .embedding (np.ndarray)
        Returns:
            context with .intent_query and .agents_required fields set
        """
        query_vector = np.array([context.embedding]).astype('float32')
        _, indices = self.index.search(query_vector, 1)
        match_index = indices[0][0]
        best_match = self.metadata[match_index]
        context.intent_query = best_match["query"]
        context.agents_required = best_match["agents_required"]
        return context
