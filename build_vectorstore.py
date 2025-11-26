import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


load_dotenv()

# ----------- Step 1: Load PDFs ----------------
DATA_PATH = "data/"

def load_pdf_files(path):
    loader = DirectoryLoader(
        path,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )
    documents = loader.load()
    print(f"[INFO] Loaded {len(documents)} pages.")
    return documents

documents = load_pdf_files(DATA_PATH)

# ----------- Step 2: Split into chunks --------
def create_chunks(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(docs)
    print(f"[INFO] Created {len(chunks)} chunks.")
    return chunks

text_chunks = create_chunks(documents)

# ----------- Step 3: Embeddings ---------------
print("[INFO] Loading embedding model...")
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ----------- Step 4: Build FAISS --------------
DB_FAISS_PATH = "vectorstore/db_faiss"

db = FAISS.from_documents(text_chunks, embedding_model)
db.save_local(DB_FAISS_PATH)

print(f"[SUCCESS] Vector database saved to: {DB_FAISS_PATH}")
