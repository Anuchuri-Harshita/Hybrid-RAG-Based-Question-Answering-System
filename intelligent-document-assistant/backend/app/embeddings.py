from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

def generate_embeddings(chunks):
    embeddings = model.encode(chunks)
    return embeddings


if __name__ == "__main__":
    sample_chunks = [
        "Java is an object-oriented programming language.",
        "Python is used for machine learning.",
        "Spring Boot is a Java framework."
    ]

    vectors = generate_embeddings(sample_chunks)

    print("Embeddings Generated Successfully!")
    print("Number of embeddings:", len(vectors))
    print("Vector dimensions:", vectors.shape)