import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.embeddings import generate_embeddings


def hybrid_search(query, chunks, top_k=3, distance_threshold=0.3):

    if not chunks:
        return []

    # 1. Generate document embeddings
    document_embeddings = np.array(
        generate_embeddings(chunks)
    ).astype("float32")

    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(document_embeddings)

    # 2. Create FAISS index
    dimension = document_embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(document_embeddings)

    # 3. Generate query embedding
    query_embedding = np.array(
        generate_embeddings([query])
    ).astype("float32")

    faiss.normalize_L2(query_embedding)

    # 4. Semantic search
    similarities, vector_indices = index.search(
        query_embedding, len(chunks)
    )

    # 5. Keyword search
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

    # 6. Hybrid ranking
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

    # 7. Filter using semantic similarity
    ranked_indices = sorted(
        combined_scores,
        key=combined_scores.get,
        reverse=True
    )

    results = []

    for idx in ranked_indices:

        similarity = float(similarities[0][idx])

        if similarity >= distance_threshold:

            results.append({
                "chunk": chunks[idx],
                "score": combined_scores[idx],
                "similarity": similarity
            })

        if len(results) == top_k:
            break

    return results


if __name__ == "__main__":

    sample_chunks = [
        "Java is an object-oriented programming language.",
        "Python is widely used in machine learning.",
        "Spring Boot is a Java framework used to build REST APIs.",
        "FAISS is used for efficient vector similarity search.",
        "BM25 is an algorithm used for keyword-based information retrieval."
    ]

    query = "What is BM25 used for?"

    results = hybrid_search(query, sample_chunks)

    print("\nHybrid Search Results:\n")

    for result in results:
        print(result["chunk"])
        print("RRF Score:", result["score"])
        print("Similarity:", result["similarity"])
        print()