
import hashlib
import re
from collections import deque
from urllib.parse import urljoin, urlparse, urldefrag

import requests
import chromadb
from bs4 import BeautifulSoup

from embedding_utils import embed_texts


# ==========================================
# CONFIGURATION
# ==========================================

START_URL = "https://www.zaio.io/"
ALLOWED_DOMAINS = {"www.zaio.io", "zaio.io"}

CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "zaio_handbook"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MAX_PAGES = 50


# ==========================================
# CLEAN URL
# ==========================================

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


# ==========================================
# EXTRACT PAGE
# ==========================================

def extract_page(url, session):
    """Download a page and extract useful text and links."""

    try:
        response = session.get(url, timeout=20)
        response.raise_for_status()

        if "text/html" not in response.headers.get("Content-Type", ""):
            return None, []

        soup = BeautifulSoup(response.text, "html.parser")

        for element in soup.select(
            "nav, header, footer, aside, script, style, "
            "noscript, svg, iframe, form"
        ):
            element.decompose()

        content = (
            soup.find("main")
            or soup.find("article")
            or soup.body
        )

        if not content:
            return None, []

        title = (
            soup.title.get_text(strip=True)
            if soup.title else url
        )

        text = content.get_text(separator=" ", strip=True)

        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)

        extracted_text = f"Page title: {title}\n{text}"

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


# ==========================================
# CRAWL WEBSITE
# ==========================================

def crawl_website():
    """Crawl publicly accessible ZAIO website pages."""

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
            if link not in visited and link not in queue:
                queue.append(link)

    session.close()

    return documents


# ==========================================
# SPLIT INTO CHUNKS
# ==========================================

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


# ==========================================
# STORE WEBSITE EMBEDDINGS
# ==========================================

def store_website_embeddings(chunks):
    """Generate Gemini embeddings and store website content."""

    client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    if not chunks:
        print("No website content was extracted.")
        return collection.count()

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print("Generating Gemini website embeddings...")

    embeddings = embed_texts(
        texts,
        task_type="RETRIEVAL_DOCUMENT"
    )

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


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("Starting ZAIO website crawler...")

    documents = crawl_website()

    print(
        f"\nPages successfully extracted: {len(documents)}"
    )

    print("Splitting website content into chunks...")

    chunks = split_into_chunks(documents)

    print(f"Total website chunks: {len(chunks)}")

    print("Generating and storing website embeddings...")

    total = store_website_embeddings(chunks)

    print("\nSuccessfully stored website content!")
    print(f"Total records in ChromaDB: {total}")


if __name__ == "__main__":
    main()
