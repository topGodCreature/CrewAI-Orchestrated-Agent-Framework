# RAG retrieval script for arXiv knowledge base
import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
CHUNKS_FILE = os.path.join(DATA_DIR, 'arxiv_chunks.json')
INDEX_FILE = os.path.join(DATA_DIR, 'arxiv_index.faiss')

model = SentenceTransformer('all-MiniLM-L6-v2')

with open(CHUNKS_FILE, 'r') as f:
    chunks = json.load(f)
index = faiss.read_index(INDEX_FILE)

def rag_query(query, top_k=3):
    query_vec = model.encode([query])
    D, I = index.search(np.array(query_vec), top_k)
    results = [chunks[i] for i in I[0]]
    return results

if __name__ == '__main__':
    q = input('Enter your AI question: ')
    results = rag_query(q)
    for i, res in enumerate(results, 1):
        print(f'\nResult {i}:')
        print(f"Title: {res['title']}")
        print(f"Abstract: {res['abstract']}")
        print(f"URL: {res['url']}")
