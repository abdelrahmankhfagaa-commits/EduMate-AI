
from rag.pdf_loader import load_pdf
from rag.chunking import split_text
from rag.embeddings import create_embeddings


# Step 1: Load PDF
pdf_path = "data/lecture 1.pdf"

text = load_pdf(pdf_path)


# Step 2: Split text into chunks
chunks = split_text(
    text,
    chunk_size=500,
    chunk_overlap=100
)


# Step 3: Convert chunks into embeddings
embeddings = create_embeddings(chunks)


# Step 4: Display results
print("\n========== EMBEDDINGS RESULTS ==========")

print("Total chunks:", len(chunks))
print("Total embeddings:", len(embeddings))

if embeddings:
    print("Vector dimensions:", len(embeddings[0]))

    print("\nFirst 10 values of the first vector:")
    print(embeddings[0][:10])
