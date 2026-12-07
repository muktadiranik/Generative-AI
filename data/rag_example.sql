-- Reset only the sample rag_notes table.
DROP TABLE IF EXISTS rag_notes;

CREATE TABLE rag_notes (
    id INTEGER PRIMARY KEY,
    content TEXT NOT NULL
);

INSERT INTO rag_notes (id, content) VALUES
    (1, 'RAG grounds responses in retrieved documents.'),
    (2, 'Document loaders ingest data from different sources.'),
    (3, 'Text splitters divide documents into smaller chunks.'),
    (4, 'Embeddings enable semantic similarity searches.'),
    (5, 'Retrievers find relevant context for generation.');
