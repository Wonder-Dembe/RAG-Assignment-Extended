import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from your .env file.")

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768

BATCH_SIZE = 10
MIN_REQUEST_INTERVAL = 15

client = genai.Client(api_key=API_KEY)

last_request_time = None


def embed_texts(texts, task_type):
    global last_request_time

    if not texts:
        return []

    all_embeddings = []

    total_batches = (
        len(texts) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for batch_number, start in enumerate(
        range(0, len(texts), BATCH_SIZE),
        start=1
    ):
        if last_request_time is not None:
            elapsed = time.monotonic() - last_request_time
            remaining = MIN_REQUEST_INTERVAL - elapsed

            if remaining > 0:
                print(
                    f"Waiting {remaining:.1f} seconds "
                    "before next Gemini request..."
                )
                time.sleep(remaining)

        batch = texts[start:start + BATCH_SIZE]

        print(
            f"Processing batch "
            f"{batch_number}/{total_batches}..."
        )

        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBEDDING_DIMENSIONS
            )
        )

        last_request_time = time.monotonic()

        if not response.embeddings:
            raise ValueError("Gemini returned no embeddings.")

        batch_embeddings = [
            item.values for item in response.embeddings
        ]

        if len(batch_embeddings) != len(batch):
            raise ValueError(
                "Embedding count does not match input count."
            )

        all_embeddings.extend(batch_embeddings)

        print(
            f"Generated embeddings: "
            f"{len(all_embeddings)}/{len(texts)}"
        )

    return all_embeddings
