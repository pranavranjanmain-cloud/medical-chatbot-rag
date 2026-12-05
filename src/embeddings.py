
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Locate the project directory
project_dir = Path(__file__).resolve().parent.parent

# 2. Locate and load the PDF
pdf_path = project_dir / "data" / "medical_book.pdf"

loader = PyPDFLoader(str(pdf_path))
documents = loader.load()

print("PDF loaded:", len(documents), "pages")

# 3. Split the documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print("Total chunks:", len(chunks))

# 4. Initialize the Hugging Face embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("\nEmbedding model initialized!")

# 5. Convert the first 3 chunks into vectors
sample_vectors = embeddings.embed_documents(
    [chunk.page_content for chunk in chunks[:3]]
)

# 6. Display the results
print("\nNumber of vectors:", len(sample_vectors))
print("Dimensions of first vector:", len(sample_vectors[0]))

print("\nFirst vector (first 10 values):")
print(sample_vectors[0][:10])
