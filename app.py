from fastapi import FastAPI
from pydantic import BaseModel
from rag import ask_question
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "https://multivendor-a326.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    userId: str = "user1"


@app.post("/chat")
def chat(request: ChatRequest):
    answer = ask_question(
        request.message,
        thread_id=request.userId
    )
    return {"answer": answer}