import os
import shutil

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from app.document_processor import extract_text_from_pdf, split_text
from app.rag_pipeline import generate_answer
from fastapi.middleware.cors import CORSMiddleware


# Initialize FastAPI
app = FastAPI(
    title="Intelligent Document Assistant",
    description="AI-powered PDF Question Answering System",
    version="1.0"
)
# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Store uploaded PDFs
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# Request model
class QuestionRequest(BaseModel):
    question: str
    filename: str


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Welcome to Intelligent Document Assistant API"
    }


# PDF upload endpoint
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    file_path = os.path.join(UPLOAD_FOLDER, os.path.basename(file.filename))

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {
        "message": "PDF uploaded successfully",
        "filename": os.path.basename(file.filename)
    }


# Ask question endpoint
@app.post("/ask")
def ask_question(request: QuestionRequest):

    file_path = os.path.join(
        UPLOAD_FOLDER,
        os.path.basename(request.filename)
    )

    if not os.path.isfile(file_path):
        raise HTTPException(
            status_code=404,
            detail="PDF not found. Please upload it first."
        )

    try:
        # Extract PDF text
        text = extract_text_from_pdf(file_path)

        # Split into chunks
        chunks = split_text(text)

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No readable text found in PDF"
            )

        # Generate answer
        result = generate_answer(request.question, chunks)

        return {
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"]
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )