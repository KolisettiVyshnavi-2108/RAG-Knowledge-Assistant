
import chromadb

from src.vector_store import (
    add_documents,
    search_documents
)


# Step 1: Create an isolated in-memory ChromaDB database
client = chromadb.EphemeralClient()

collection = client.get_or_create_collection(
    name="rag_documents_test",
    metadata={"hnsw:space": "cosine"}
)


# Step 2: Sample documents
documents = [
    "Artificial Intelligence enables machines to perform intelligent tasks.",
    "Machine Learning is a subset of Artificial Intelligence."
]


# Sample 3-dimensional embeddings for testing only
embeddings = [
    [0.1, 0.2, 0.3],
    [0.4, 0.5, 0.6]
]


# Metadata matching the production ingestion structure
metadatas = [
    {
        "source": "ai_notes.pdf",
        "page_number": 1,
        "chunk_index": 0
    },
    {
        "source": "ai_notes.pdf",
        "page_number": 2,
        "chunk_index": 1
    }
]


# Step 3: Store documents for the first time
add_documents(
    collection,
    documents,
    embeddings,
    metadatas
)

first_count = collection.count()

print("After first insertion:", first_count)


# Step 4: Insert the same documents again
add_documents(
    collection,
    documents,
    embeddings,
    metadatas
)

second_count = collection.count()

print("After second insertion:", second_count)


# Step 5: Verify duplicate prevention
assert first_count == 2
assert second_count == first_count

print("Duplicate prevention test passed!")


# Step 6: Test semantic search
query_embedding = [0.4, 0.5, 0.6]

results = search_documents(
    collection,
    query_embedding,
    n_results=2
)


print("\nSearch results:")

for index, document in enumerate(
    results["documents"][0],
    start=1
):

    print(f"\nResult {index}:")
    print("Document:", document)
    print(
        "Distance:",
        results["distances"][0][index - 1]
    )


print("\nVector store tests completed!")
