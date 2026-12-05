
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

# 1. Find the project directory
project_dir = Path(__file__).resolve().parent.parent

# 2. Define the PDF file location
pdf_path = project_dir / "data" / "medical_book.pdf"

# 3. Load the PDF
loader = PyPDFLoader(str(pdf_path))
documents = loader.load()

# 4. Display the results
print("PDF loaded successfully!")
print("Total pages:", len(documents))

# 5. Display text from the first page
print("\nFirst page content:\n")
print(documents[10].page_content[:1000])

# 6. Display metadata
print("\nFirst page metadata:")
print(documents[0].metadata)
