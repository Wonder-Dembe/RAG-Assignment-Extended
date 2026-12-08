
from pathlib import Path

import chromadb

from pypdf import PdfReader
from embedding_utils import embed_texts


# ==========================================
# CONFIGURATION
# ==========================================

PDF_PATH = Path("handbook/handbook.pdf")
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "zaio_handbook"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


# ==========================================
# EXTRACT TEXT FROM PDF
# ==========================================

def extract_text(pdf_path):
    """Extract text from every page of the handbook."""

    reader = PdfReader(str(pdf_path))
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():
            documents.append({
                "text": text,
                "page": page_number
            })

    return documents


# ==========================================
# SPLIT TEXT INTO CHUNKS
# ==========================================

def split_into_chunks(documents):
    """Split PDF text into overlapping chunks."""

    chunks = []

    for document in documents:

        text = document["text"]
        page = document["page"]

        start = 0
        chunk_number = 0

        while start < len(text):

            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page,
                    "chunk_number": chunk_number
                })

                chunk_number += 1

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# ==========================================
# STORE EMBEDDINGS IN CHROMADB
# ==========================================

def create_vector_database(chunks):
    """Generate Gemini embeddings and store handbook chunks."""

    client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    if not chunks:
        print("No handbook content found.")
        return collection.count()

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print("Generating Gemini handbook embeddings...")

    embeddings = embed_texts(
        texts,
        task_type="RETRIEVAL_DOCUMENT"
    )

    ids = [
        f"handbook_chunk_{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "source": "Handbook",
            "page": chunk["page"],
            "chunk_number": chunk["chunk_number"]
        }
        for chunk in chunks
    ]

    print("Saving handbook records to ChromaDB...")

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return collection.count()


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("Starting handbook processing...")

    if not PDF_PATH.exists():
        print(
            f"ERROR: Handbook PDF not found at {PDF_PATH}"
        )
        return

    print("\nExtracting handbook text...")

    documents = extract_text(PDF_PATH)

    print(
        f"Pages containing text: {len(documents)}"
    )

    print("\nSplitting handbook into chunks...")

    chunks = split_into_chunks(documents)

    print(
        f"Total handbook chunks: {len(chunks)}"
    )

    print("\nCreating handbook embeddings...")

    total = create_vector_database(chunks)

    print("\n================================")
    print("HANDBOOK PROCESSING SUCCESSFUL!")
    print(f"Handbook chunks: {len(chunks)}")
    print(f"Total ChromaDB records: {total}")
    print("================================")


if __name__ == "__main__":
    main()
