from pydantic import BaseModel
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from app.core.rag import get_chain

class Chat(BaseModel):
    message: str

router = APIRouter()

@router.post("/chat")
async def chat(chat: Chat):
    chain = get_chain()
    def generate():
        for chunk in chain.stream(chat.message):
            yield chunk
    
    return StreamingResponse(generate(), media_type="text/plain")