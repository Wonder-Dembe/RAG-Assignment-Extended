
import hashlib
import re
from collections import deque
from urllib.parse import urljoin, urlparse, urldefrag

import requests
import chromadb
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer


# Configuration
START_URL = "https://www.zaio.io/"
ALLOWED_DOMAINS = {"www.zaio.io", "zaio.io"}

CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "zaio_handbook"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MAX_PAGES = 50

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def clean_url(url):
    """Remove fragments and query strings from URLs."""

    url, _ = urldefrag(url)
    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        return None

    if parsed.netloc.lower() not in ALLOWED_DOMAINS:
        return None

    if re.search(
        r"\.(pdf|jpg|jpeg|png|gif|svg|zip|css|js|xml|mp4|webp)$",
        parsed.path.lower()
    ):
        return None

    return url.rstrip("/") or START_URL


def extract_page(url, session):
    """Download a page and extract its useful text and links."""

    try:
        response = session.get(url, timeout=20)
        response.raise_for_status()

        if "text/html" not in response.headers.get("Content-Type", ""):
            return None, []

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove unnecessary website elements
        for element in soup.select(
            "nav, header, footer, aside, script, style, "
            "noscript, svg, iframe, form"
        ):
            element.decompose()

        # Prefer the main content area
        content = (
            soup.find("main")
            or soup.find("article")
            or soup.body
        )

        if not content:
            return None, []

        title = soup.title.get_text(strip=True) if soup.title else url

        text = content.get_text(separator=" ", strip=True)

        # Clean unnecessary whitespace
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)

        extracted_text = f"Page title: {title}\n{text}"

        # Collect internal links
        links = []

        for link in soup.find_all("a", href=True):
            absolute_url = urljoin(url, link["href"])
            cleaned = clean_url(absolute_url)

            if cleaned:
                links.append(cleaned)

        return extracted_text, links

    except requests.RequestException as error:
        print(f"Could not access {url}: {error}")
        return None, []


def crawl_website():
    """Crawl publicly accessible pages on the ZAIO website."""

    session = requests.Session()

    session.headers.update({
        "User-Agent": "Mozilla/5.0 (compatible; ZaioRAGBot/1.0)"
    })

    visited = set()
    queue = deque([START_URL])
    documents = []

    while queue and len(visited) < MAX_PAGES:

        url = queue.popleft()

        if url in visited:
            continue

        visited.add(url)

        print(f"Crawling: {url}")

        text, links = extract_page(url, session)

        if text and len(text) > 100:
            documents.append({
                "text": text,
                "url": url
            })

        for link in links:
            if link not in visited:
                if link not in queue:
                    queue.append(link)

    session.close()

    return documents


def split_into_chunks(documents):
    """Split website content into overlapping chunks."""

    chunks = []

    for document in documents:

        text = document["text"]
        url = document["url"]

        start = 0
        chunk_number = 0

        while start < len(text):

            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "url": url,
                    "chunk_number": chunk_number
                })

                chunk_number += 1

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


def store_website_embeddings(chunks):
    """Generate embeddings and store website content in ChromaDB."""

    print("Loading embedding model...")

    model = SentenceTransformer(EMBEDDING_MODEL)

    client = chromadb.PersistentClient(path=CHROMA_PATH)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    # Remove previous website records before rebuilding
    existing = collection.get(
        where={"source": "Website"}
    )

    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    if not chunks:
        print("No website content was extracted.")
        return collection.count()

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        show_progress_bar=True
    ).tolist()

    ids = [
        hashlib.sha256(
            f"{chunk['url']}_{chunk['chunk_number']}".encode()
        ).hexdigest()
        for chunk in chunks
    ]

    metadatas = [
        {
            "source": "Website",
            "url": chunk["url"],
            "chunk_number": chunk["chunk_number"]
        }
        for chunk in chunks
    ]

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return collection.count()


def main():

    print("Starting ZAIO website crawler...")

    documents = crawl_website()

    print(f"\nPages successfully extracted: {len(documents)}")

    print("Splitting website content into chunks...")

    chunks = split_into_chunks(documents)

    print(f"Total website chunks: {len(chunks)}")

    print("Generating and storing website embeddings...")

    total = store_website_embeddings(chunks)

    print(f"\nSuccessfully stored website content!")
    print(f"Total chunks in ChromaDB: {total}")


if __name__ == "__main__":
    main()
