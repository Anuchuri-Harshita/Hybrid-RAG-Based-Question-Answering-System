from document_processor import extract_text_from_pdf, split_text

pdf_path = "uploads/sample.pdf"

# Extract text
text = extract_text_from_pdf(pdf_path)

print("PDF Text Extracted Successfully!")

# Split text
chunks = split_text(text)

print("\nTotal Chunks:", len(chunks))

print("\nFirst Chunk:")
print(chunks[0])