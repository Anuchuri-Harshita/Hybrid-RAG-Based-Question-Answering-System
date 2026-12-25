import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from app.hybrid_search import hybrid_search
from app.document_processor import extract_text_from_pdf, split_text
# Load environment variables
load_dotenv()

# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)


def generate_answer(query, chunks):

    # Step 1: Retrieve relevant chunks
    results = hybrid_search(
        query,
        chunks,
        top_k=3,
        distance_threshold=0.3
    )

    # Step 2: Check whether relevant chunks exist
    if not results:
        return {
            "answer": "The document does not contain the answer.",
            "sources": []
        }

    # Step 3: Prepare context
    context = "\n\n".join(
        result["chunk"] for result in results
    )

    # Step 4: Create prompt
    prompt = f"""
    You are an intelligent document assistant.

    Answer the question directly using only the provided context.

    If the answer is unavailable in the context,
    clearly say that the document does not contain the answer.

    Context:
    {context}

    Question:
    {query}
    Instructions:
- Give only the answer.
- Do not say "Based on the document" or "According to the document".
- Do not repeat the question.
- Avoid unnecessary introductions.
- Use simple, clear language.
- If the answer is not available in the context, say:
  "The document does not contain the answer."
    Answer:
    """

    # Step 5: Generate answer
    response = llm.invoke(prompt)

    # Step 6: Return answer and sources
    answer = "".join(
        block["text"]
        for block in response.content
        if isinstance(block, dict) and "text" in block
    ) if isinstance(response.content, list) else response.content

    return {
        "answer": answer,
        "sources": [result["chunk"] for result in results]
    }

if __name__ == "__main__":

    pdf_path = "uploads/sample.pdf"

    # Extract text from PDF
    text = extract_text_from_pdf(pdf_path)

    # Split text into chunks
    chunks = split_text(text)

    print("Total chunks:", len(chunks))

    # Ask a question
    query = input("\nAsk a question about your PDF: ")

    result = generate_answer(query, chunks)

    print("\nGenerated Answer:\n")
    print(result["answer"])

    print("\nSource Chunks:\n")

    for source in result["sources"]:
        print("-", source)