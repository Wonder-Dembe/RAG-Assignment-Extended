
# ZAIO Multi-Source RAG Assistant

## 1. Project Overview

This project is a Retrieval-Augmented Generation (RAG) assistant that answers questions using information from two knowledge sources:

- The ZAIO Student Handbook PDF.
- The official ZAIO website: https://www.zaio.io

The assistant retrieves relevant information from a ChromaDB vector database and uses the Google Gemini API to generate answers based only on the retrieved context.

It also provides source references so users can identify where the information was obtained.

## 2. Technologies Used

- Python 3.12
- FastAPI
- ChromaDB
- Sentence Transformers
- Google Gemini API
- BeautifulSoup4
- Requests
- PyPDF
- Pytest
- Uvicorn

## 3. Project Features

- Extracts text from the Student Handbook PDF.
- Crawls and extracts content from the ZAIO website.
- Cleans and splits extracted content into smaller chunks.
- Generates embeddings using the all-MiniLM-L6-v2 model.
- Stores handbook and website content in the same ChromaDB collection.
- Stores source metadata, including PDF page numbers and website URLs.
- Retrieves relevant information using semantic similarity.
- Generates answers using Google Gemini.
- Restricts answers to the retrieved knowledge base content.
- Returns an exact fallback response when information is unavailable.
- Provides a REST API through FastAPI.
- Includes automated API tests using Pytest.

## 4. Knowledge Base

The project uses a shared ChromaDB collection named `zaio_handbook`.

The database contains two types of records:

| Source | Metadata |
|---|---|
| Student Handbook | Source name, PDF page number and chunk number |
| ZAIO Website | Source name, page URL and chunk number |

The embedding model used is:

`all-MiniLM-L6-v2`

## 5. Project Structure

```text
RAG Assignment/
│
├── handbook/
│   └── handbook.pdf
│
├── tests/
│   └── test_api.py
│
├── chroma_db/
│
├── .env
├── .gitignore
├── pytest.ini
├── main.py
├── rag.py
├── process_handbook.py
├── process_website.py
├── requirements.txt
└── README.md
```

## 6. Installation and Setup

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd "RAG Assignment"
```

Replace the repository URL with the actual GitHub repository address.

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure the Gemini API key

Create a `.env` file in the project root.

Add:

```text
GEMINI_API_KEY=your_api_key_here
```

Do not upload your actual API key to GitHub.

## 7. Building the Knowledge Base

Make sure the Student Handbook PDF is located inside the `handbook` folder.

### Step 1: Process the handbook

```bash
python process_handbook.py
```

This extracts PDF text, creates chunks, generates embeddings and stores the records in ChromaDB.

### Step 2: Process the ZAIO website

```bash
python process_website.py
```

This crawls the ZAIO website, extracts and cleans website content, creates chunks and stores the embeddings in the same ChromaDB collection.

Both scripts can be run again to refresh their respective source records.

## 8. Running the RAG Assistant

Run the interactive assistant:

```bash
python rag.py
```

Enter a question when prompted.

Type `exit` to close the assistant.

## 9. Running the FastAPI Server

Start the API:

```bash
uvicorn main:app --reload
```

The API runs locally at:

http://127.0.0.1:8000

Open the interactive API documentation:

http://127.0.0.1:8000/docs

## 10. API Usage

### POST /ask

The endpoint accepts a question in JSON format.

Example request:

```json
{
  "question": "What technologies are covered in the Student Handbook?"
}
```

Example response:

```json
{
  "answer": "The technologies include HTML, CSS, JavaScript, ReactJS and NodeJS.",
  "source": [
    "Student Handbook - Page 23"
  ]
}
```

The answer and source references depend on the question and retrieved content.

### Unsupported questions

If the information cannot be found in the available knowledge base, the assistant returns:

```json
{
  "answer": "I could not find that information in the available knowledge base.",
  "source": []
}
```

### Error handling

- HTTP 400: Empty question.
- HTTP 422: Missing or invalid question field.
- HTTP 502: Answer-generation error.

## 11. Automated Testing

The project uses Pytest to test the API.

Run the tests:

```bash
python -m pytest -v
```

The test suite covers:

1. Home endpoint.
2. Empty question validation.
3. Missing question validation.
4. Student Handbook question.
5. ZAIO website question.
6. Unsupported question and fallback response.

Latest recorded test result:

```text
6 passed in 22.02s
```

The API tests use mocked RAG responses for the handbook, website and fallback cases. Manual Swagger testing was also performed against the running RAG API.

## 12. n8n Workflow Preparation

The API can be integrated into n8n to automate question-and-answer workflows.

Suggested workflow:

1. Receive a question using an n8n Webhook or chat trigger.
2. Send the question to the FastAPI endpoint using an HTTP Request node.
3. Configure the HTTP Request node to use POST.
4. Set the URL to the FastAPI `/ask` endpoint.
5. Set the request body to JSON:

```json
{
  "question": "What courses does ZAIO offer?"
}
```

6. Receive the answer and source references from the API.
7. Return or forward the response using an appropriate n8n node.

For cloud-hosted n8n, the locally running API must be made accessible through a deployed server or secure tunnel. The local `127.0.0.1` address is not directly accessible to cloud-hosted n8n.

## 13. Author

ZAIO Full-Stack AI Engineer Bootcamp  
Multi-Source RAG Assignment

