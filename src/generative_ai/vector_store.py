import os
import faiss
import numpy as np
import pickle
from typing import List, Any
from sentence_transformers import SentenceTransformer
from generative_ai.embedding import EmbeddingPipeline


class FaissVectorStore:
    def __init__(self, persist_directory: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200):
        self.persist_directory = persist_directory
        os.makedirs(self.persist_directory, exist_ok=True)
        self.index = None
        self.metadata = []
        self.embedding_model = embedding_model
        self.model = SentenceTransformer(embedding_model)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def build_from_documents(self, documents: List[Any]):
        pipeline = EmbeddingPipeline(
            model_name=self.embedding_model,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        chunks = pipeline.chunk_documents(documents)
        embeddings = np.ascontiguousarray(
            pipeline.embed_chunks(chunks), dtype=np.float32
        )
        self.index = faiss.IndexFlatL2(embeddings.shape[1])
        self.index.add(embeddings)
        self.metadata = chunks
        self.save()

    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[Any] = None):
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional array.")
        if metadatas is None:
            metadatas = [None] * embeddings.shape[0]
        if len(metadatas) != embeddings.shape[0]:
            raise ValueError(
                "Metadata count must match the number of embeddings.")
        if self.index is None:
            self.index = faiss.IndexFlatL2(embeddings.shape[1])
        elif self.index.d != embeddings.shape[1]:
            raise ValueError(
                "Embedding dimension must match the index dimension.")
        self.index.add(embeddings)
        self.metadata.extend(metadatas)
        self.save()

    def save(self):
        if self.index is None:
            raise ValueError("No index to save.")
        faiss.write_index(
            self.index, os.path.join(self.persist_directory, "index.faiss")
        )
        with open(os.path.join(self.persist_directory, "metadata.pkl"), "wb") as f:
            pickle.dump(self.metadata, f)

    def load(self):
        faiss_path = os.path.join(self.persist_directory, "index.faiss")
        metadata_path = os.path.join(self.persist_directory, "metadata.pkl")
        if os.path.exists(faiss_path) and os.path.exists(metadata_path):
            self.index = faiss.read_index(faiss_path)
            with open(metadata_path, "rb") as f:
                self.metadata = pickle.load(f)
        else:
            self.index = None
            self.metadata = []

    def search(self, query_embedding: np.ndarray, k: int = 5):
        if self.index is None:
            raise ValueError("No index available for search.")
        query_embedding = np.asarray(query_embedding, dtype=np.float32).reshape(
            1, -1
        )
        if query_embedding.shape[1] != self.index.d:
            raise ValueError("Query dimension must match the index dimension.")
        if k <= 0:
            return []
        distances, indices = self.index.search(query_embedding, k)
        return list(
            (self.metadata[i], float(distance))
            for i, distance in zip(indices[0], distances[0])
            if 0 <= i < len(self.metadata))

    def query(self, query: str, k: int = 5):
        query_embedding = self.model.encode(
            query, convert_to_numpy=True
        )
        return self.search(query_embedding, k=k)


if __name__ == "__main__":
    from generative_ai.data_loader import load_documents
    documents = load_documents("../../data")
    vector_store = FaissVectorStore("faiss_store")
    vector_store.build_from_documents(documents)
    vector_store.load()
    print(f"Search results: {vector_store.query('What is generative AI?')}")
