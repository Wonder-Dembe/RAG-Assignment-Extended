
from fastapi.testclient import TestClient
from main import app
from rag import FALLBACK_ANSWER

client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["endpoint"] == "POST /ask"


def test_empty_question():
    response = client.post(
        "/ask",
        json={"question": ""}
    )

    assert response.status_code == 400


def test_missing_question():
    response = client.post("/ask", json={})

    assert response.status_code == 422


def test_handbook_question(monkeypatch):
    def mock_ask_question(question):
        return {
            "answer": "The technologies include HTML, CSS, JavaScript, ReactJS and NodeJS.",
            "source": ["Student Handbook - Page 23"]
        }

    monkeypatch.setattr("main.ask_question", mock_ask_question)

    response = client.post(
        "/ask",
        json={"question": "What technologies are covered in the Student Handbook?"}
    )

    assert response.status_code == 200
    data = response.json()
    assert "HTML" in data["answer"]
    assert "ReactJS" in data["answer"]
    assert "Student Handbook - Page 23" in data["source"]


def test_website_question(monkeypatch):
    def mock_ask_question(question):
        return {
            "answer": "ZAIO offers Software Development and Data Science programmes.",
            "source": ["https://www.zaio.io/programmes"]
        }

    monkeypatch.setattr("main.ask_question", mock_ask_question)

    response = client.post(
        "/ask",
        json={"question": "What courses does ZAIO offer?"}
    )

    assert response.status_code == 200
    data = response.json()
    assert "Software Development" in data["answer"]
    assert any("zaio.io" in source for source in data["source"])


def test_unsupported_question(monkeypatch):
    def mock_ask_question(question):
        return {
            "answer": FALLBACK_ANSWER,
            "source": []
        }

    monkeypatch.setattr("main.ask_question", mock_ask_question)

    response = client.post(
        "/ask",
        json={"question": "What is the population of Mars?"}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == FALLBACK_ANSWER
    assert data["source"] == []
