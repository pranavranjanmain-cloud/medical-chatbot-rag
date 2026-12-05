
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Locate the project directory
project_dir = Path(__file__).resolve().parent.parent

# 2. Locate the existing ChromaDB database
vectorstore_path = project_dir / "vectorstore"

# 3. Initialize the same embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Load the existing ChromaDB database
vector_store = Chroma(
    collection_name="medical_knowledge",
    persist_directory=str(vectorstore_path),
    embedding_function=embeddings
)

print("ChromaDB loaded successfully!")
print("Stored vectors:", vector_store._collection.count())

# 5. Define a user query
query = "What is diabetes?"

# 6. Perform similarity search
retrieved_docs = vector_store.similarity_search(
    query,
    k=3
)

# 7. Display retrieved results
print("\nUser question:", query)
print("\nRetrieved documents:\n")

for i, doc in enumerate(retrieved_docs, start=1):
    print(f"\n--- Result {i} ---")
    print("Content:")
    print(doc.page_content)

    print("\nMetadata:")
    print(doc.metadata)
