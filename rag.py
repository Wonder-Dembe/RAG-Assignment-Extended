
import os

import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer


# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is missing from your .env file."
    )

CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "zaio_handbook"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-3.5-flash-lite"

N_RESULTS = 10

# ChromaDB default distance metric is squared L2.
# This is an initial threshold; we will validate it
# using the test questions.
MAX_DISTANCE = 1.3

FALLBACK_ANSWER = (
    "I could not find that information in the available knowledge base."
)


# ==========================================
# INITIALIZE CLIENTS
# ==========================================

print("Connecting to Gemini...")

gemini_client = genai.Client(api_key=API_KEY)

print("Connecting to ChromaDB...")

client = chromadb.PersistentClient(
    path=CHROMA_PATH
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

print("Loading embedding model...")

model = SentenceTransformer(
    EMBEDDING_MODEL
)

print("RAG assistant initialized successfully!")


# ==========================================
# RETRIEVE RELEVANT INFORMATION
# ==========================================

def retrieve_relevant_chunks(question, n_results=N_RESULTS):
    """
    Search both the Student Handbook and ZAIO Website.
    Return relevant chunks with their source metadata.
    """

    if collection.count() == 0:
        return []

    question_embedding = model.encode(
        [question]
    ).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=min(n_results, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):

        metadata = metadata or {}

        # Ignore irrelevant chunks
        if distance > MAX_DISTANCE:
            continue

        source_type = metadata.get("source")

        # Handbook source
        if source_type == "Handbook":

            page = metadata.get("page")

            source = f"Student Handbook - Page {page}"

        # Website source
        elif source_type == "Website":

            source = metadata.get("url")

        else:
            continue

        retrieved_chunks.append({
            "text": document,
            "source": source,
            "source_type": source_type,
            "distance": distance
        })

    return retrieved_chunks


# ==========================================
# GENERATE ANSWER USING GEMINI
# ==========================================

def generate_answer(question, retrieved_chunks):
    """
    Generate an answer using retrieved information only.
    """

    if not retrieved_chunks:

        return {
            "answer": FALLBACK_ANSWER,
            "source": []
        }

    context = ""

    for index, chunk in enumerate(
        retrieved_chunks,
        start=1
    ):

        context += f"""
SOURCE {index}: {chunk['source']}

CONTENT:
{chunk['text']}

--------------------------------
"""

    prompt = f"""
You are a reliable ZAIO RAG assistant.

Your task is to answer questions using ONLY the
information contained in the retrieved context below.

STRICT RULES:

1. Use only the provided context.
2. Do not use your general knowledge.
3. Do not invent facts or information.
4. Do not assume information that is not explicitly
   supported by the retrieved context.
5. If the context does not contain enough information
   to answer the question, respond with exactly:

"{FALLBACK_ANSWER}"

6. Answer clearly and directly.
7. Do not invent sources or page numbers.

AVAILABLE KNOWLEDGE:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    answer = (response.text or "").strip()

    if not answer:
        answer = FALLBACK_ANSWER

    # Identify whether the answer was refused
    if FALLBACK_ANSWER.lower() in answer.lower():

        return {
            "answer": FALLBACK_ANSWER,
            "source": []
        }

    # Return the sources used for the retrieved context
    sources = list(dict.fromkeys(
        chunk["source"]
        for chunk in retrieved_chunks
    ))

    return {
        "answer": answer,
        "source": sources
    }


# ==========================================
# MAIN RAG FUNCTION
# ==========================================

def ask_question(question):
    """
    Retrieve information and generate an answer
    from the combined knowledge base.
    """

    question = question.strip()

    if not question:
        return {
            "answer": FALLBACK_ANSWER,
            "source": []
        }

    chunks = retrieve_relevant_chunks(question)

    result = generate_answer(
        question,
        chunks
    )

    return result


# ==========================================
# RUN FROM TERMINAL
# ==========================================

if __name__ == "__main__":

    print("\n================================")
    print("ZAIO RAG ASSISTANT")
    print("================================")

    while True:

        question = input(
            "\nAsk a question (or type 'exit'): "
        )

        if question.lower().strip() == "exit":
            print("Goodbye!")
            break

        result = ask_question(question)

        print("\nANSWER:")
        print(result["answer"])

        print("\nSOURCE:")

        if result["source"]:

            for source in result["source"]:
                print(source)

        else:
            print("No source found.")
