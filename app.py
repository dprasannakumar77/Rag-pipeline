import os
from fastapi import FastAPI, Form
from fastapi.responses import JSONResponse

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from transformers import pipeline

# ---------------- Config ----------------
BASE_DIR = os.getcwd()
PDF_FILE = os.path.join(BASE_DIR, "sample1.pdf")
VECTOR_STORE_DIR = os.path.join(BASE_DIR, "vectordb")

os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

# ---------------- Hugging Face Model Names ----------------
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # Embeddings
LLM_MODEL_NAME = "google/flan-t5-base"                           # Language Model (RAG)

# ---------------- Hugging Face Models ----------------
embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

generator = pipeline(
    "text2text-generation",
    model=LLM_MODEL_NAME,
    max_length=512
)
llm = HuggingFacePipeline(pipeline=generator)

# ---------------- FastAPI ----------------
app = FastAPI(title="HuggingFace RAG Backend")

# ---------------- Helper Functions ----------------

def process_pdf(file_path):
    """Load PDF, split text, create or update FAISS vector store"""
    loader = PyPDFLoader(file_path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(pages)

    # Load or create vector store
    if os.path.exists(VECTOR_STORE_DIR) and os.listdir(VECTOR_STORE_DIR):
        vectordb = FAISS.load_local(
            VECTOR_STORE_DIR,
            embedding_model,
            allow_dangerous_deserialization=True
        )
        vectordb.add_documents(chunks)
    else:
        vectordb = FAISS.from_documents(chunks, embedding_model)

    vectordb.save_local(VECTOR_STORE_DIR)
    return vectordb

def load_vectorstore():
    """Load existing FAISS vector store"""
    if os.path.exists(VECTOR_STORE_DIR) and os.listdir(VECTOR_STORE_DIR):
        return FAISS.load_local(
            VECTOR_STORE_DIR,
            embedding_model,
            allow_dangerous_deserialization=True
        )
    return None

def create_qa_chain(vectordb):
    """Create RetrievalQA chain"""
    retriever = vectordb.as_retriever(search_kwargs={"k": 5})
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
    return qa_chain, retriever

# ---------------- Auto-load PDF ----------------
if os.path.exists(PDF_FILE):
    print(f"Processing '{PDF_FILE}' into FAISS vector store...")
    process_pdf(PDF_FILE)
else:
    print(f"No PDF found at '{PDF_FILE}'. Place 'sample1.pdf' in project root.")

# ---------------- API Endpoint ----------------
@app.post("/query/")
async def query_rag(question: str = Form(...)):
    """Query the preloaded PDF using RAG"""
    vectordb = load_vectorstore()
    if vectordb is None:
        return JSONResponse({"error": "No documents available. Add 'sample1.pdf' in project root."}, status_code=400)

    qa_chain, retriever = create_qa_chain(vectordb)

    # Retrieve context
    docs = retriever.get_relevant_documents(question)
    if not docs:
        return {"question": question, "answer": "Sorry, no relevant content found in the PDF."}

    try:
        response = qa_chain.invoke({"query": question})
        return {
            "question": question,
            "answer": response["result"],
            "context_docs": [d.page_content for d in docs]
        }
    except Exception as e:
        return {"error": str(e)}
