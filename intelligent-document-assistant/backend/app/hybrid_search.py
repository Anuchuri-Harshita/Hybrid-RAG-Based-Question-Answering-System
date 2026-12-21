import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.embeddings import generate_embeddings


def hybrid_search(query, chunks, top_k=3):

    # 1. Generate embeddings for document chunks
    document_embeddings = generate_embeddings(chunks)

    # 2. Create FAISS vector index
    document_embeddings = np.array(
        document_embeddings
    ).astype("float32")

    dimension = document_embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(document_embeddings)

    # 3. Generate query embedding
    query_embedding = generate_embeddings([query])

    query_embedding = np.array(
        query_embedding
    ).astype("float32")

    # 4. Perform semantic search
    distances, vector_indices = index.search(
        query_embedding, min(top_k, len(chunks))
    )

    # 5. Perform keyword search using BM25
    tokenized_chunks = [
        chunk.lower().split() for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_chunks)

    keyword_scores = bm25.get_scores(
        query.lower().split()
    )

    keyword_indices = np.argsort(
        keyword_scores
    )[::-1][:top_k]

    # 6. Combine rankings using Reciprocal Rank Fusion
    combined_scores = {}

    for rank, idx in enumerate(vector_indices[0]):
        combined_scores[int(idx)] = (
            combined_scores.get(int(idx), 0)
            + 1 / (60 + rank + 1)
        )

    for rank, idx in enumerate(keyword_indices):
        combined_scores[int(idx)] = (
            combined_scores.get(int(idx), 0)
            + 1 / (60 + rank + 1)
        )

    # 7. Return top relevant chunks
    ranked_indices = sorted(
        combined_scores,
        key=combined_scores.get,
        reverse=True
    )[:top_k]

    results = []

    for idx in ranked_indices:
        results.append({
            "chunk": chunks[idx],
            "score": combined_scores[idx]
        })

    return results


if __name__ == "__main__":

    sample_chunks = [
        "Java is an object-oriented programming language.",
        "Python is widely used in machine learning.",
        "Spring Boot is a Java framework used to build REST APIs.",
        "FAISS is used for efficient vector similarity search.",
        "BM25 is an algorithm used for keyword-based information retrieval."
    ]

    query = "How can I build REST APIs using Java?"

    results = hybrid_search(
        query,
        sample_chunks,
        top_k=3
    )

    print("\nHybrid Search Results:\n")

    for result in results:
        print(result["chunk"])
        print("Score:", result["score"])
        print()