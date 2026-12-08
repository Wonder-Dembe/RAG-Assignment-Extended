
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag import ask_question

app = FastAPI(
    title="ZAIO Multi-Source RAG API",
    description="Ask questions about the ZAIO Student Handbook and ZAIO website.",
    version="2.0.0"
)


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    answer: str
    source: list[str]


@app.get("/")
def home():
    return {
        "message": "ZAIO Multi-Source RAG API is running!",
        "endpoint": "POST /ask"
    }


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:
        result = ask_question(question)

        return AnswerResponse(
            answer=result["answer"],
            source=result["source"]
        )

    except Exception as error:
        print(f"Error generating answer: {error}")

        raise HTTPException(
            status_code=502,
            detail="Unable to generate an answer. Please try again."
        )
