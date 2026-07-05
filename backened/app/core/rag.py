from dotenv import load_dotenv
import os

from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient

load_dotenv()

_chain_instance = None

URL = os.getenv("URL")
API_KEY = os.getenv("API_SECRET")
GEMINI = os.getenv("GEMINI")
MODEL = os.getenv("MODEL")
def get_embeddings():
   return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=GEMINI
    )

def get_retriever():

    client = QdrantClient(url=URL, api_key=API_KEY)

    vector_store = QdrantVectorStore(
        embedding=get_embeddings(),
        client=client,
        collection_name="personal"
    )

    return vector_store.as_retriever(search_kwargs={"k" : 3})

def rag_chain():
    retriever = get_retriever()

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        google_api_key=GEMINI,
        temperature=0.2
    )

    template="""You are an expert AI Assistant. 
    Use the following pieces of retrieved context to answer the user's question professionally. 
    Answer should be in paragraph don't make headings and points clear and concise answer
    If you do not know the answer based on the context, politely say that Sorry I don't have enough information to give you answer. 
    Keep the answer concise and clear.

    Context:
    {context}

    Question: {question}

    Helpful Answer:"""

    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "/n/n".join(doc.page_content for doc in docs)
    
    rag_ = (
        { "context" : retriever | format_docs, "question" : RunnablePassthrough() }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_

def get_chain():
    global _chain_instance
    if _chain_instance is None:
        _chain_instance = rag_chain()
    return _chain_instance

