from fastapi import FastAPI
from app.routes import chat

app = FastAPI(title="Personal Chatbot")

app.include_router(chat.router)

@app.get("/")
def get_resutl():
    return {"message" : "Personal Chat Bot API is running"}