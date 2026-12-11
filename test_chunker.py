
from src.chunker import split_text_into_chunks
from src.config import CHUNK_SIZE, CHUNK_OVERLAP

# Test 1: Empty input
chunks = split_text_into_chunks("")
assert chunks == []
print("Test 1 passed: Empty input")

# Test 2: Whitespace-only input
chunks = split_text_into_chunks("     ")
assert chunks == []
print("Test 2 passed: Whitespace-only input")

# Test 3: Text shorter than chunk size
chunks = split_text_into_chunks("A" * 500)
assert len(chunks) == 1
assert len(chunks[0]) == 500
print("Test 3 passed: Short text")

# Test 4: Text exactly equal to chunk size
chunks = split_text_into_chunks("A" * CHUNK_SIZE)
assert len(chunks) == 1
assert len(chunks[0]) == CHUNK_SIZE
print("Test 4 passed: Exact chunk size")

# Test 5: Text longer than chunk size
chunks = split_text_into_chunks("A" * 1500)
assert len(chunks) == 2
assert len(chunks[0]) == 1000
assert len(chunks[1]) == 700

# Verify overlap
assert chunks[0][-CHUNK_OVERLAP:] == chunks[1][:CHUNK_OVERLAP]

print("Test 5 passed: Long text and overlap")

print("\nAll 5 edge-case tests passed!")
