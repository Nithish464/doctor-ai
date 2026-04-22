import os
import warnings
warnings.filterwarnings("ignore")

import logging
logging.disable(logging.WARNING)

from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DATA_PATH = "data"
DB_PATH = "chroma_db"

# ✅ Only these 4 PDFs allowed
ALLOWED_FILES = {"Dehydration.pdf", "ANEMIA.pdf", "HYPERTENSION.pdf", "diabetes.pdf"}


# 🔹 Load PDF
def load_pdfs():
    docs = []
    for file in os.listdir(DATA_PATH):
        if file.endswith(".pdf") and file in ALLOWED_FILES:
            loader = PyMuPDFLoader(os.path.join(DATA_PATH, file))
            pdf_docs = loader.load()

            # filter empty pages
            pdf_docs = [d for d in pdf_docs if d.page_content.strip() != ""]

            for d in pdf_docs:
                d.metadata["source"] = file

            docs.extend(pdf_docs)
            print(f"✅ Loaded: {file} | Pages: {len(pdf_docs)}")
        elif file.endswith(".pdf") and file not in ALLOWED_FILES:
            print(f"⏭️  Skipped (not in allowed list): {file}")

    return docs


# 🔹 Split into chunks
def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )
    chunks = splitter.split_documents(docs)

    # remove empty chunks
    chunks = [c for c in chunks if c.page_content.strip() != ""]

    print(f"📦 Total chunks created: {len(chunks)}")
    return chunks


# 🔹 Create DB
def create_db(chunks):
    if len(chunks) == 0:
        print("❌ ERROR: No chunks created. Use a proper text-based PDF.")
        return

    print("⏳ Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # Remove old DB if exists, rebuild fresh
    import shutil
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)
        print("🗑️  Old DB cleared")

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_PATH
    )

    print("✅ DB created successfully!")
    return db


# 🔹 MAIN
if __name__ == "__main__":
    print("=" * 50)
    print("   MEDICAL AI — INGEST PIPELINE")
    print("=" * 50)

    docs = load_pdfs()
    print(f"\n📄 Total pages loaded: {len(docs)}")

    if not docs:
        print("❌ No valid PDFs found. Place your PDFs in the 'data/' folder.")
        exit(1)

    chunks = split_docs(docs)
    create_db(chunks)

    print("\n🎉 Done! Run query.py to start diagnosing.")