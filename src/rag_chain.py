
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)


def build_rag_chain():

    # 1. Locate project directory
    project_dir = Path(__file__).resolve().parent.parent
    vectorstore_path = project_dir / "vectorstore"

    # 2. Initialize embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 3. Load ChromaDB
    vector_store = Chroma(
        collection_name="medical_knowledge",
        persist_directory=str(vectorstore_path),
        embedding_function=embeddings
    )

    # 4. Create retriever
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    # 5. Initialize Qwen3
    llm = ChatOllama(
        model="qwen3:4b",
        temperature=0
    )

    # 6. Format retrieved documents
    def format_docs(docs):
        formatted_docs = []

        for doc in docs:
            page = doc.metadata.get("page_label", "Unknown")

            formatted_docs.append(
                f"Source page: {page}\n{doc.page_content}"
            )

        return "\n\n".join(formatted_docs)

    # 7. Create prompt
    prompt = ChatPromptTemplate.from_template("""
    You are a medical information assistant.

    Answer using the provided context.

    Instructions:
    - Do not invent medical facts.
    - If the context does not contain the answer, say so.
    - Do not diagnose or prescribe medicines.
    - Do not present outdated information as current guidance.
    - Encourage users to consult qualified healthcare professionals.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """)

    # 8. Build RAG chain
    rag_chain = (
        RunnableParallel({
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        })
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# Run a test only when this file is executed directly
if __name__ == "__main__":
    rag_chain = build_rag_chain()

    query = "What is diabetes?"

    response = rag_chain.invoke(query)

    print("\nChatbot answer:\n")
    print(response)
