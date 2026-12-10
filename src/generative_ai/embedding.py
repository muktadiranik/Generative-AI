from typing import List, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
from generative_ai.data_loader import load_documents


class EmbeddingPipeline:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = SentenceTransformer(model_name)

    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )
        return splitter.split_documents(documents)

    def embed_chunks(self, chunks: List[Any]) -> np.ndarray:
        texts = [chunk.page_content for chunk in chunks]
        return self.model.encode(texts, convert_to_numpy=True)


if __name__ == "__main__":
    documents = load_documents("../../data")
    pipeline = EmbeddingPipeline()
    chunks = pipeline.chunk_documents(documents)
    embeddings = pipeline.embed_chunks(chunks)
    print(
        f"Created {len(chunks)} chunks with embeddings of shape {embeddings.shape}.")
