from langchain_community.document_loaders import TextLoader
import os
from pathlib import Path

def load_document():
    current_dir=Path(__file__).resolve().parent.parent


    file = current_dir / "uploads" / "nlp_article.txt"
    print(file)

    loader = TextLoader(file_path=str(file), encoding="utf-8")
    document = loader.load()

    print(f"Document is loding Successfully")
    print(f"Total Length Document : {len(document)}")

    return document

if __name__ == "__main__":
    load_document()