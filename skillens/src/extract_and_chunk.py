import os
import json
import pickle
import fitz
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

INPUT_FOLDER = "student_profiles"
OUTPUT_FOLDER = "output"

CHUNKS_FILE = os.path.join(OUTPUT_FOLDER, "processed_chunks.json")
FAISS_INDEX_FILE = os.path.join(OUTPUT_FOLDER, "faiss_index.bin")
METADATA_FILE = os.path.join(OUTPUT_FOLDER, "faiss_metadata.pkl")


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text directly from a text-based PDF using PyMuPDF.
    """
    doc = fitz.open(pdf_path)
    pages = []

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        pages.append(f"--- Page {page_num} ---\n{text}")

    doc.close()
    return "\n\n".join(pages)


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100):
    """
    Split text into overlapping chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return splitter.split_text(text)


def process_pdfs():
    """
    Extract + chunk all PDFs from student_profiles folder.
    """
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    all_chunks = []

    for file_name in os.listdir(INPUT_FOLDER):
        if not file_name.lower().endswith(".pdf"):
            continue

        pdf_path = os.path.join(INPUT_FOLDER, file_name)
        student_id = os.path.splitext(file_name)[0]

        print(f"\nProcessing PDF: {file_name}")

        extracted_text = extract_text_from_pdf(pdf_path)
        chunks = chunk_text(extracted_text)

        print(f"Total chunks created: {len(chunks)}")

        for i, chunk in enumerate(chunks, start=1):
            all_chunks.append({
                "chunk_id": f"{student_id}_chunk_{i}",
                "student_id": student_id,
                "source_type": "resume",
                "file_name": file_name,
                "text": chunk
            })

    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"\nSaved chunks to: {CHUNKS_FILE}")
    return all_chunks


def build_faiss_index(chunks):
    """
    Generate embeddings and store them in FAISS.
    """
    texts = [chunk["text"] for chunk in chunks]

    print("\nLoading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Generating embeddings...")
    embeddings = model.encode(texts, convert_to_numpy=True)

    print(f"Embedding shape: {embeddings.shape}")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings.astype(np.float32))

    faiss.write_index(index, FAISS_INDEX_FILE)

    with open(METADATA_FILE, "wb") as f:
        pickle.dump(chunks, f)

    print(f"FAISS index saved to: {FAISS_INDEX_FILE}")
    print(f"Metadata saved to: {METADATA_FILE}")
    print(f"Total indexed chunks: {len(chunks)}")


if __name__ == "__main__":
    chunks = process_pdfs()
    build_faiss_index(chunks)