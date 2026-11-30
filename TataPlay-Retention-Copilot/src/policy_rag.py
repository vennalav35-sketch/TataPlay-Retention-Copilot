
from pathlib import Path

from pathlib import Path
import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
POLICY_DIR = BASE_DIR / "data" / "policies"
DB_DIR = BASE_DIR / "outputs" / "policy_chroma_db"

COLLECTION_NAME = "tataplay_policies"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K = 3


def load_policy_files():
    """Load all supported policy documents."""

    files = sorted(
        list(POLICY_DIR.glob("*.txt"))
        + list(POLICY_DIR.glob("*.md"))
    )

    if not files:
        raise FileNotFoundError(
            f"No policy files found in: {POLICY_DIR}"
        )

    documents = []

    for file_path in files:
        text = file_path.read_text(encoding="utf-8").strip()

        if text:
            documents.append((file_path.name, text))

    return documents


def split_into_chunks(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split policy text into overlapping chunks."""

    chunks = []
    start = 0

    while start + overlap < len(text):
        chunk = text[start:start + size].strip()

        if chunk:
            chunks.append(chunk)

        start += size - overlap

    return chunks


def build_policy_index():
    """Build a searchable ChromaDB policy collection."""

    print("\nLoading policy documents...")

    policy_documents = load_policy_files()

    client = chromadb.PersistentClient(path=str(DB_DIR))

    embedding_function = ONNXMiniLM_L6_V2()

    # Remove the old collection before rebuilding.
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )

    all_chunks = []
    all_ids = []
    all_metadata = []

    for file_name, text in policy_documents:

        chunks = split_into_chunks(text)

        for index, chunk in enumerate(chunks):

            all_chunks.append(chunk)
            all_ids.append(f"{file_name}_{index}")

            all_metadata.append({
                "source": file_name,
                "chunk": index
            })

    if not all_chunks:
        raise ValueError("No policy text found.")

    collection.add(
        ids=all_ids,
        documents=all_chunks,
        metadatas=all_metadata
    )

    print(f"Policy files loaded: {len(policy_documents)}")
    print(f"Total text chunks indexed: {len(all_chunks)}")
    print("Policy index created successfully!")

    return client, collection


def retrieve_policy_context(collection, question, top_k=TOP_K):
    """Retrieve the most relevant policy chunks."""

    count = collection.count()

    if count == 0:
        return []

    results = collection.query(
        query_texts=[question],
        n_results=min(top_k, count)
    )

    retrieved_chunks = []

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):

        retrieved_chunks.append({
            "text": document,
            "source": metadata["source"],
            "chunk": metadata["chunk"],
            "distance": distance,
            "similarity": 1 - distance
        })

    return retrieved_chunks


def main():

    print("=" * 55)
    print("TATA PLAY POLICY RAG - DOCUMENT RETRIEVAL")
    print("=" * 55)

    client, collection = build_policy_index()

    print("\nAsk questions about policy documents.")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nYour question: ").strip()

        if question.lower() in {"exit", "quit"}:
            print("Exiting Policy RAG.")
            break

        if not question:
            print("Please enter a question.")
            continue

        results = retrieve_policy_context(collection, question)

        print("\nRelevant policy information:")
        print("-" * 55)

        for index, result in enumerate(results, start=1):

            print(f"\nResult {index}")
            print(f"Source: {result['source']}")
            print(f"Chunk: {result['chunk']}")
            print(f"Similarity: {result['similarity']:.4f}")
            print(f"Content:\n{result['text']}")


if __name__ == "__main__":
    main()
import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
POLICY_DIR = BASE_DIR / "data" / "policies"
DB_DIR = BASE_DIR / "outputs" / "policy_chroma_db"

COLLECTION_NAME = "tataplay_policies"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K = 3

def load_policy_files():
    """Load all supported policy documents."""
    files = sorted(
        list(POLICY_DIR.glob("*.txt"))
        + list(POLICY_DIR.glob("*.md"))
    )

    if not files:
        raise FileNotFoundError(
            f"No .txt or .md policy files found in: {POLICY_DIR}"
        )

    documents = []

    for file_path in files:
        text = file_path.read_text(encoding="utf-8").strip()

        if text:
            documents.append((file_path.name, text))

    return documents


def split_into_chunks(text):
    """Split policy text into overlapping character chunks."""
    chunks = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def build_policy_index():
    """Create a searchable ChromaDB collection from policy files."""
    print("\nLoading policy documents...")

    policy_documents = load_policy_files()

    client = chromadb.PersistentClient(path=str(DB_DIR))
    embedding_function = ONNXMiniLM_L6_V2()

    # Rebuild the collection to avoid duplicate or outdated chunks.
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )

    all_chunks = []
    all_ids = []
    all_metadata = []

    for file_name, text in policy_documents:
        chunks = split_into_chunks(text)

        for index, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"{file_name}_{index}")

            all_metadata.append({
                "source": file_name,
                "chunk": index
            })

    if not all_chunks:
        raise ValueError("No text content found in the policy files.")

    collection.add(
        ids=all_ids,
        documents=all_chunks,
        metadatas=all_metadata
    )

    print(f"Policy files loaded: {len(policy_documents)}")
    print(f"Total text chunks indexed: {len(all_chunks)}")
    print("Policy index created successfully!")

    return client, collection


def retrieve_policy_context(collection, question, top_k=TOP_K):
    """Retrieve the most relevant policy chunks for a question."""
    results = collection.query(
        query_texts=[question],
        n_results=min(top_k, collection.count())
    )

    retrieved_chunks = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved_chunks.append({
            "text": document,
            "source": metadata["source"],
            "chunk": metadata["chunk"],
            "distance": distance
        })

    return retrieved_chunks


def main():
    print("=" * 55)
    print("TATA PLAY POLICY RAG - DOCUMENT RETRIEVAL")
    print("=" * 55)

    client, collection = build_policy_index()

    print("\nAsk questions about the policy documents.")
    print("Type 'exit' to stop.")

    while True:
        question = input("\nYour question: ").strip()

        if question.lower() in {"exit", "quit"}:
            print("Exiting Policy RAG.")
            break

        if not question:
            print("Please enter a question.")
            continue

        results = retrieve_policy_context(collection, question)

        print("\nRelevant policy information:")
        print("-" * 55)

        for index, result in enumerate(results, start=1):
            print(f"\nResult {index}")
            print(f"Source: {result['source']}")
            print(f"Chunk: {result['chunk']}")
            print(f"Distance: {result['distance']:.4f}")
            print(f"Content:\n{result['text']}")


if __name__ == "__main__":
    main()
