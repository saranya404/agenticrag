
from pathlib import Path

from app.rag.chunker import split_text
from langchain_text_splitters import RecursiveCharacterTextSplitter


# 1. Read the sample text file
file_path = Path("tests/chunking_comparison_sample.txt")

text = file_path.read_text(encoding="utf-8")


# 2. Common settings
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50


# 3. Fixed-size character chunking (your original strategy)
fixed_chunks = split_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
)


# 4. Recursive character splitting
recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", " ", ""],
    length_function=len
)

recursive_chunks = recursive_splitter.split_text(text)


# 5. Display comparison
print("\n========== FIXED-SIZE CHUNKING ==========")

for i, chunk in enumerate(fixed_chunks):
    print(f"\nChunk {i + 1} | Length: {len(chunk)}")
    print(chunk)


print("\n========== RECURSIVE CHARACTER SPLITTING ==========")

for i, chunk in enumerate(recursive_chunks):
    print(f"\nChunk {i + 1} | Length: {len(chunk)}")
    print(chunk)


# 6. Summary
print("\n========== COMPARISON SUMMARY ==========")

print("Fixed-size chunks:", len(fixed_chunks))
print("Recursive chunks:", len(recursive_chunks))

print(
    "Fixed-size maximum length:",
    max(map(len, fixed_chunks), default=0)
)

print(
    "Recursive maximum length:",
    max(map(len, recursive_chunks), default=0)
)
