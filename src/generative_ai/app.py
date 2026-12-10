from generative_ai.data_loader import load_documents
from generative_ai.embedding import EmbeddingPipeline
from generative_ai.vector_store import FaissVectorStore
from generative_ai.search import RAGSearch


if __name__ == "__main__":
    documents = load_documents("../../data")
    print(f"Loaded {len(documents)} documents.")
    pipeline = EmbeddingPipeline()
    chunks = pipeline.chunk_documents(documents)
    embeddings = pipeline.embed_chunks(chunks)
    print(
        f"Created {len(chunks)} chunks with embeddings of shape {embeddings.shape}."
    )
    store = FaissVectorStore()
    store.add_embeddings(embeddings, chunks)
    store.save()
    print(f"Saved vector store to {store.persist_directory}.")
    rag_search = RAGSearch()
    response = rag_search.search_and_summarize(
        "What are the key points in the documents about RAG?")
    print(response)
