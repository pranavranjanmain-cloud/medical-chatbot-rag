# Medical Chatbot — RAG-Based Medical Information Assistant

A local, AI-powered medical information chatbot built using **LangChain, Retrieval-Augmented Generation (RAG), ChromaDB, Hugging Face embeddings, Ollama and Flask**.

The application retrieves relevant information from a medical PDF knowledge base and uses a locally running Qwen3 4B model to generate context-grounded responses.

> **Disclaimer:** This is an educational project and is not a clinically validated medical system. It must not be used for diagnosis, treatment decisions, prescriptions or emergencies. Always consult a qualified healthcare professional.

## 1. Project Overview

Traditional chatbots may generate answers using information learned during model training. This project uses Retrieval-Augmented Generation (RAG) to provide the language model with relevant passages retrieved from a supplied medical document.

The objective is to build a local-first medical information assistant without depending on a paid cloud LLM API.

## 2. Features

- PDF document loading and text extraction.
- Text splitting using LangChain's RecursiveCharacterTextSplitter.
- Semantic embeddings using Hugging Face Sentence Transformers.
- Local vector storage using ChromaDB.
- Similarity-based document retrieval.
- RAG pipeline using LangChain Runnables.
- Local LLM inference using Qwen3 4B through Ollama.
- Flask backend for handling user questions.
- HTML, CSS and JavaScript-based chatbot interface.
- Context-based responses with basic instructions against unsupported medical claims.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.11 |
| LLM | Qwen3 4B |
| LLM runtime | Ollama |
| LLM orchestration | LangChain |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Vector database | ChromaDB |
| PDF processing | PyPDF |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |

## 4. System Architecture

```text
              Medical PDF
                   |
                   v
             PDF Loader
                   |
                   v
             Text Splitter
                   |
                   v
          Hugging Face Embeddings
                   |
                   v
              ChromaDB
           (Vector Database)
                   |
                   |
User Question      |
      |            |
      v            |
Embedding Model    |
      |            |
      v            v
       Similarity Search
                |
                v
             Retriever
                |
                v
       Retrieved Documents
                |
                v
          Prompt Template
                |
                v
          Qwen3 4B (Ollama)
                |
                v
          Generated Answer
                |
                v
          Flask Backend
                |
                v
          Chatbot Interface
```

## 5. How RAG Works in This Project

**Step 1 — Document Loading**

PyPDFLoader extracts text and metadata from the supplied medical PDF.

**Step 2 — Text Splitting**

RecursiveCharacterTextSplitter divides extracted text into smaller chunks.

Current configuration:
- Chunk size: 500 characters
- Chunk overlap: 50 characters

**Step 3 — Embedding Generation**

The `all-MiniLM-L6-v2` model converts text chunks into 384-dimensional numerical vectors.

**Step 4 — Vector Storage**

ChromaDB stores the embeddings, original text and associated metadata locally.

**Step 5 — Retrieval**

A user question is converted into an embedding and compared with the stored vectors. The retriever returns the three most similar chunks.

**Step 6 — Answer Generation**

The retrieved context and user question are passed into a LangChain prompt template. Qwen3 4B generates the response using the supplied context.

**Step 7 — Web Application**

Flask receives the question from the browser, invokes the RAG chain and returns the generated answer to the frontend.

## 6. Project Structure

```text
Medical_Chatbot/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── medical_book.pdf
│
├── src/
│   ├── data_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   └── rag_chain.py
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
├── research/
│
└── vectorstore/
```

The medical PDF and generated vector database are stored locally and are not included in GitHub by default.

## 7. Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Ollama
- A computer capable of running the selected local language model

### Step 1 — Clone the repository

```bash
git clone https://github.com/pranavranjanmain-cloud/medical-chatbot-rag.git

cd medical-chatbot-rag
```

### Step 2 — Create a virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv

.\.venv\Scripts\Activate.ps1
```

### Step 3 — Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4 — Install and download the local LLM

Install Ollama from:

https://ollama.com/

Download the model:

```bash
ollama pull qwen3:4b
```

Make sure the Ollama service is running before starting the application.

### Step 5 — Add the medical PDF

Place your legally obtained and appropriately licensed medical PDF inside:

```text
data/
```

The current application expects the filename:

```text
medical_book.pdf
```

### Step 6 — Build the vector database

From the project root, run:

```bash
python src/vector_store.py
```

This processes the PDF, generates embeddings and stores them in the local ChromaDB directory.

### Step 7 — Start the application

```bash
python app.py
```

Open the application in your browser:

http://127.0.0.1:5000

## 8. Current Development Results

During development with the selected medical PDF, the following results were observed:

| Metric | Observed result |
|---|---:|
| PDF pages loaded | 637 |
| Text chunks generated | 5,961 |
| Embedding dimensions | 384 |
| Retrieved chunks per query | 3 |
| Local LLM | Qwen3 4B |

These are development-run observations, not benchmark results or guarantees for other documents.

## 9. Current Limitations

- The quality of responses depends on the quality and completeness of the supplied medical documents.
- The selected encyclopedia may contain outdated medical information.
- Retrieval can return partially relevant or mixed-topic chunks.
- The current system uses basic similarity retrieval without a validated relevance threshold.
- The model can still generate incorrect or unsupported information.
- Medical safety instructions are prompt-based and are not a substitute for clinical validation.
- Source-page references generated in responses are not yet independently verified citations.
- The application has not been validated for clinical use or production deployment.

## 10. Future Improvements

- Improve chunking and retrieval quality.
- Add verified source citations to chatbot responses.
- Implement retrieval evaluation and relevance thresholds.
- Add stronger application-level medical safety checks.
- Integrate reliable, current and appropriately licensed medical knowledge sources.
- Improve frontend usability and chat history.
- Add automated testing and logging.
- Prepare the application for secure deployment.

## 11. Medical Disclaimer

This project is developed strictly for educational and experimental purposes.

It does not provide medical diagnosis, treatment recommendations or prescriptions. It should not be used to make healthcare decisions or replace consultation with qualified healthcare professionals.

Do not submit personal or confidential patient information to this prototype.

## 12. Author

**Pranav Ranjan**

GitHub: https://github.com/pranavranjanmain-cloud

Project repository: https://github.com/pranavranjanmain-cloud/medical-chatbot-rag
