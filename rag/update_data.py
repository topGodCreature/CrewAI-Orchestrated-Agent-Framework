# RAG update script for arXiv knowledge base
import os
import json
import feedparser
import numpy as np
import faiss
from datetime import datetime
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../utils')))
from embedding import EmbeddingService

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
CHUNKS_FILE = os.path.join(DATA_DIR, 'arxiv_chunks.json')
INDEX_FILE = os.path.join(DATA_DIR, 'arxiv_index.faiss')
os.makedirs(DATA_DIR, exist_ok=True)

def fetch_arxiv_papers(categories=None, max_results=20):
    if categories is None:
        categories = ["cs.AI", "cs.LG", "cs.CV", "cs.CL", "q-bio.NC"]
    all_papers = []
    for cat in categories:
        url = f"http://export.arxiv.org/api/query?search_query=cat:{cat}&sortBy=lastUpdatedDate&max_results={max_results}"
        feed = feedparser.parse(url)
        for entry in feed.entries:
            paper = {
                'arxiv_id': entry.id.split('/')[-1],
                'title': entry.title,
                'abstract': entry.summary,
                'published_date': entry.published,
                'authors': [a.name for a in entry.authors],
                'url': entry.link,
                'category': cat
            }
            all_papers.append(paper)
    unique_papers = {p['arxiv_id']: p for p in all_papers}
    return list(unique_papers.values())

def load_existing_chunks():
    if os.path.exists(CHUNKS_FILE):
        with open(CHUNKS_FILE, 'r') as f:
            return json.load(f)
    return []

def save_chunks(chunks):
    with open(CHUNKS_FILE, 'w') as f:
        json.dump(chunks, f, indent=2)

def embed_and_index(chunks):
    embedder = EmbeddingService()
    texts = [f"Title: {c['title']}\nAbstract: {c['abstract']}" for c in chunks]
    embeddings = embedder.embed_query(texts)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    faiss.write_index(index, INDEX_FILE)

def update_arxiv_knowledge_base():
    print('Fetching latest arXiv AI papers...')
    new_papers = fetch_arxiv_papers(max_results=30)
    existing_chunks = load_existing_chunks()
    existing_ids = {c['arxiv_id'] for c in existing_chunks}
    fresh_papers = [p for p in new_papers if p['arxiv_id'] not in existing_ids]
    if fresh_papers:
        print(f'Adding {len(fresh_papers)} new papers.')
        all_chunks = fresh_papers + existing_chunks
        save_chunks(all_chunks)
        embed_and_index(all_chunks)
        print('Knowledge base updated.')
    else:
        print('No new papers found. Knowledge base is up to date.')

if __name__ == '__main__':
    update_arxiv_knowledge_base()
