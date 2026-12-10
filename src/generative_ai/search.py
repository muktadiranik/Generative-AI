import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from generative_ai.vector_store import FaissVectorStore
from generative_ai.data_loader import load_documents

load_dotenv()


class RAGSearch:
    def __init__(self, persist_directory: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", llm_model: str = "openai/gpt-oss-20b"):
        self.vector_store = FaissVectorStore(
            persist_directory, embedding_model)
        faiss_path = os.path.join(persist_directory, "index.faiss")
        meta_path = os.path.join(persist_directory, "metadata.pkl")
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):

            documents = load_documents("../../data")
            self.vector_store.build_from_documents(documents)
        else:
            self.vector_store.load()
        groq_api_key = os.getenv("GROQ_API_KEY")
        self.llm = ChatGroq(groq_api_key=groq_api_key, model_name=llm_model)

    def search_and_summarize(self, query: str, k: int = 5) -> str:
        results = self.vector_store.query(query, k=k)
        # FAISS returns (Document, distance) tuples; text is in page_content.
        texts = [
            document.page_content
            for document, _distance in results
            if document is not None and document.page_content.strip()
        ]
        context = "\n\n".join(texts)
        if not context:
            return "No relevant documents found."
        prompt = f"""Summarize the following context for the query: '{query}'\n\nContext:\n{context}\n\nSummary:"""
        response = self.llm.invoke([prompt])
        return response.content


if __name__ == "__main__":
    rag_search = RAGSearch()
    query = "What is RAG?"
    print(rag_search.search_and_summarize(query))
