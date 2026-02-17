import json
import numpy as np
import faiss
import os
import sys
# Explicitly add the project root to sys.path
PROJECT_ROOT = '/Users/stranger/Desktop/agents'
sys.path.insert(0, PROJECT_ROOT)
print('sys.path:', sys.path)
from utils.embedding import EmbeddingService

def build_intent_index(intent_bank_path, output_dir):
    """
    Build and save FAISS index and metadata from intent bank.
    Args:
        intent_bank_path: Path to the intent_bank.json file
        output_dir: Directory to save the index and metadata files
    """
    import traceback
    os.makedirs(output_dir, exist_ok=True)
    embedding_service = EmbeddingService()

    # Load intent bank
    try:
        with open(intent_bank_path, 'r') as f:
            intent_bank = json.load(f)
    except Exception as e:
        print(f"[ERROR] Failed to load intent bank: {e}")
        return
    if not intent_bank or not isinstance(intent_bank, list):
        print("[ERROR] Intent bank is empty or not a list.")
        return

    embeddings = []
    metadata = []
    failed = 0
    for i, entry in enumerate(intent_bank):
        query = entry.get("query", "").strip()
        if not query:
            print(f"[WARNING] Skipping entry {i} with empty query.")
            failed += 1
            continue
        try:
            embedding = embedding_service.embed_query(query)
            embeddings.append(embedding)
            metadata.append(entry)
        except Exception as e:
            print(f"[ERROR] Failed to embed query at entry {i}: {query}\n  {e}")
            failed += 1

    if not embeddings:
        print("[ERROR] No valid embeddings generated. Exiting.")
        return
    embeddings_array = np.array(embeddings).astype('float32')
    if len(set(e.shape[0] for e in embeddings)) > 1:
        print("[ERROR] Not all embeddings have the same dimension!")
        return
    dimension = embeddings_array.shape[1]
    print(f"[INFO] Embedding dimension: {dimension}")

    try:
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings_array)
    except Exception as e:
        print(f"[ERROR] Failed to create or add to FAISS index: {e}")
        traceback.print_exc()
        return

    try:
        faiss.write_index(index, os.path.join(output_dir, "intent_index.faiss"))
        with open(os.path.join(output_dir, "intent_metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)
    except Exception as e:
        print(f"[ERROR] Failed to save index or metadata: {e}")
        return

    print(f"[SUCCESS] Saved index and metadata to {output_dir}")
    print(f"- Index contains {index.ntotal} vectors of dimension {dimension}")
    print(f"- Metadata contains {len(metadata)} examples")
    if failed:
        print(f"[WARNING] {failed} entries failed or were skipped.")

if __name__ == "__main__":
    build_intent_index(
        intent_bank_path="input/data/intent_bank.json",
        output_dir="input/index"
    )
