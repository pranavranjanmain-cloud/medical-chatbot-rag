
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Locate the project directory
project_dir = Path(__file__).resolve().parent.parent

# 2. Locate the PDF
pdf_path = project_dir / "data" / "medical_book.pdf"

# 3. Load the PDF
loader = PyPDFLoader(str(pdf_path))
documents = loader.load()

print("PDF loaded successfully!")
print("Total pages:", len(documents))

# 4. Create the text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# 5. Split the documents into chunks
chunks = text_splitter.split_documents(documents)

# 6. Display the results
print("\nText splitting completed!")
print("Total chunks:", len(chunks))

# 7. Display the first chunk
print("\nFirst chunk:\n")
print(chunks[0].page_content)

# 8. Display its metadata
print("\nFirst chunk metadata:")
print(chunks[0].metadata)
