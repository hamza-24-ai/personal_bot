from app.utils.loader import load_document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_chunks():
    document = load_document()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 50
    )

    chunks = splitter.split_documents(document)
    print(f"Chunks are created successfully")
    print(f"Total length of chunks {len(chunks)}")

    return chunks


if __name__ == "__main__":
    load_chunks()