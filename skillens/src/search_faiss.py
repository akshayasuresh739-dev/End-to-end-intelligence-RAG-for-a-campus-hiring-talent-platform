import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

FAISS_INDEX_FILE = "output/faiss_index.bin"
METADATA_FILE = "output/faiss_metadata.pkl"


def search_faiss(query: str, top_k: int = 3):
    print("Loading FAISS index...")
    index = faiss.read_index(FAISS_INDEX_FILE)

    print("Loading metadata...")
    with open(METADATA_FILE, "rb") as f:
        metadata = pickle.load(f)

    print("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print(f"\nQuery: {query}")
    query_embedding = model.encode([query], convert_to_numpy=True).astype(np.float32)

    distances, indices = index.search(query_embedding, top_k)

    print("\nTop results:\n")
    for rank, idx in enumerate(indices[0], start=1):
        if idx == -1:
            continue

        item = metadata[idx]
        print("=" * 80)
        print(f"Rank       : {rank}")
        print(f"Chunk ID   : {item['chunk_id']}")
        print(f"Student ID : {item['student_id']}")
        print(f"File Name  : {item['file_name']}")
        print(f"Source Type: {item['source_type']}")
        print(f"Distance   : {distances[0][rank - 1]}")
        print("Text:")
        print(item["text"][:1000])
        print()


if __name__ == "__main__":
    search_faiss("student with fitness training, nutrition knowledge, and CPR certification", top_k=3)