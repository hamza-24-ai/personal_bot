from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from app.utils.splits import load_chunks
import os
from dotenv import load_dotenv

load_dotenv()

URL=os.getenv("URL")
API_SECRET=os.getenv("API_SECRET")
MODEL=os.getenv("MODEL")
GEMINI=os.getenv("GEMINI")

client = QdrantClient(
    url=URL,
    api_key=API_SECRET
)

if client.collection_exists(collection_name="personal"):
    client.delete_collection(collection_name="personal")

def get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=GEMINI
    )

def store_qdrant():
    chunks = load_chunks()

    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        url=URL,
        api_key=API_SECRET,
        collection_name="personal"
    )

    print("All data stored in Qdrant Successfull")
    print(f"Total vectors : {client.count(collection_name="personal")}")

    return vector_store


if __name__ == "__main__":
    store_qdrant()