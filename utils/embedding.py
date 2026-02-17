from sentence_transformers import SentenceTransformer

class EmbeddingService:
    """
    Phase 1: Generates an embedding vector for user queries
    """
    
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        """Initialize with the specified embedding model"""
        self.model = SentenceTransformer("BAAI/bge-large-en-v1.5", device='cpu')
        # self.model = SentenceTransformer(model_name, device='cpu')
    
    def embed_query(self, query_text):
        """Generate embedding for a query text"""
        if not query_text:
            raise ValueError("Query text cannot be empty")
        embedding = self.model.encode(query_text)
        return embedding
