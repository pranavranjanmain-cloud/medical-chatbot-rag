
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Locate project directory
project_dir = Path(__file__).resolve().parent.parent

# 2. Locate PDF and vector database folder
pdf_path = project_dir / "data" / "medical_book.pdf"
vectorstore_path = project_dir / "vectorstore"

# 3. Load PDF
loader = PyPDFLoader(str(pdf_path))
documents = loader.load()

print("PDF loaded:", len(documents), "pages")

# 4. Split PDF into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print("Total chunks:", len(chunks))

# 5. Initialize embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model initialized!")

# 6. Create vector database directory
vectorstore_path.mkdir(parents=True, exist_ok=True)

# 7. Store all chunks and their embeddings in ChromaDB
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    ids=[f"medical-{i}" for i in range(len(chunks))],
    collection_name="medical_knowledge",
    persist_directory=str(vectorstore_path)
)

print("\nData successfully stored in ChromaDB!")
print("Total stored vectors:", vector_store._collection.count())
print("Database location:", vectorstore_path)
