import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from services.plagiarism_service import load_model, predict

app = FastAPI(
    title="AI Plagiarism Checker API",
    description="Backend middleware for Streamlit frontend to check plagiarism.",
)

origins = ["http://localhost:8501", "http://127.0.0.1:8501", "http://localhost"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["*"],
)


class TextRequest(BaseModel):
    text: str


@app.on_event("startup")
def startup_event() -> None:
    """Load the model once at startup for better performance."""
    load_model()


@app.post("/check-plagiarism")
def check_plagiarism(request: TextRequest):
    """Accept user text and return plagiarism results in JSON."""
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Text field must not be empty.")

    start_time = time.perf_counter()
    result = predict(request.text.strip())
    elapsed = time.perf_counter() - start_time

    return {
        "plagiarism": result["plagiarism"],
        "matches": result["matches"],
        "device": result["device"],
        "dataset_size": result["dataset_size"],
        "response_time_seconds": round(elapsed, 4),
    }
