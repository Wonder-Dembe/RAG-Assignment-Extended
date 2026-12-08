
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ==========================================
# CONFIGURATION
# ==========================================

PDF_PATH = Path("handbook/handbook.pdf")
CHROMA_PATH = "chroma_db"

COLLECTION_NAME = "zaio_handbook"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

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
    """Generate embeddings and store handbook chunks."""

    print("Loading embedding model...")

    model = SentenceTransformer(EMBEDDING_MODEL)

    client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    # Get existing records and their metadata
    print("Checking existing database records...")

    all_records = collection.get(
        include=["metadatas"]
    )

    # Identify old handbook records and legacy records
    # that do not have source metadata.
    records_to_delete = []

    for record_id, metadata in zip(
        all_records["ids"],
        all_records["metadatas"]
    ):

        if not metadata:

            records_to_delete.append(record_id)

        elif metadata.get("source") == "Handbook":

            records_to_delete.append(record_id)

        elif "source" not in metadata:

            records_to_delete.append(record_id)

    # Delete only old handbook and legacy records
    if records_to_delete:

        print(
            f"Removing {len(records_to_delete)} "
            "old handbook/legacy records..."
        )

        collection.delete(
            ids=records_to_delete
        )

    if not chunks:

        print("No handbook content found.")

        return collection.count()

    # Prepare text and embeddings
    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print("Generating handbook embeddings...")

    embeddings = model.encode(
        texts,
        show_progress_bar=True
    ).tolist()

    # Create unique IDs
    ids = [
        f"handbook_chunk_{i}"
        for i in range(len(chunks))
    ]

    # Create metadata
    metadatas = []

    for chunk in chunks:

        metadatas.append({
            "source": "Handbook",
            "page": chunk["page"],
            "chunk_number": chunk["chunk_number"]
        })

    # Store records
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

    # Check whether PDF exists
    if not PDF_PATH.exists():

        print(
            "ERROR: Handbook PDF not found at "
            f"{PDF_PATH}"
        )

        return

    # Extract PDF content
    print("\nExtracting handbook text...")

    documents = extract_text(PDF_PATH)

    print(
        f"Pages containing text: {len(documents)}"
    )

    # Split into chunks
    print("\nSplitting handbook into chunks...")

    chunks = split_into_chunks(documents)

    print(
        f"Total handbook chunks: {len(chunks)}"
    )

    # Store embeddings
    print("\nCreating vector database...")

    total = create_vector_database(chunks)

    print("\n================================")

    print("HANDBOOK PROCESSING SUCCESSFUL!")

    print(f"Handbook chunks: {len(chunks)}")

    print(f"Total ChromaDB records: {total}")

    print("================================")


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    main()
