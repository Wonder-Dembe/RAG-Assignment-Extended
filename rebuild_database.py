
import shutil
from pathlib import Path

import chromadb

from process_handbook import (
    extract_text,
    split_into_chunks as split_handbook_chunks,
    create_vector_database,
    PDF_PATH,
    CHROMA_PATH,
    COLLECTION_NAME
)

from process_website import (
    crawl_website,
    split_into_chunks as split_website_chunks,
    store_website_embeddings
)


def main():

    print("Starting complete knowledge base rebuild...")

    # Remove the old database containing old embeddings.
    if Path(CHROMA_PATH).exists():
        print("Removing old ChromaDB database...")
        shutil.rmtree(CHROMA_PATH)

    # Create a fresh ChromaDB collection.
    client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )

    client.create_collection(
        name=COLLECTION_NAME
    )

    print("\nProcessing Student Handbook...")

    documents = extract_text(PDF_PATH)
    handbook_chunks = split_handbook_chunks(documents)

    print(f"Handbook chunks: {len(handbook_chunks)}")

    create_vector_database(handbook_chunks)

    print("\nProcessing ZAIO website...")

    website_documents = crawl_website()
    website_chunks = split_website_chunks(website_documents)

    print(f"Website pages: {len(website_documents)}")
    print(f"Website chunks: {len(website_chunks)}")

    store_website_embeddings(website_chunks)

    # Check final database.
    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    print("\n================================")
    print("KNOWLEDGE BASE REBUILD COMPLETE!")
    print(f"Total records: {collection.count()}")
    print("================================")


if __name__ == "__main__":
    main()
