# AI Talent Advisor - Phase 1

## Completed
- PDF resume ingestion from `student_profiles/`
- Direct text extraction using PyMuPDF
- Chunking using RecursiveCharacterTextSplitter
- Metadata generation for each chunk
- Output stored in `output/processed_chunks.json`

## Run
```bash
pip install -r requirements.txt
python src/extract_and_chunk.py