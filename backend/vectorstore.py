
from pathlib import Path
from uuid import uuid4
from collections import Counter

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from backend.embeddings import get_embedding_model


# ==========================================
# CONFIGURATION
# ==========================================

VECTORSTORE_DIR = Path(__file__).resolve().parent / "faiss_index"


# ==========================================
# LOAD FAISS DATABASE
# ==========================================

def load_vectorstore():

    index_file = VECTORSTORE_DIR / "index.faiss"
    metadata_file = VECTORSTORE_DIR / "index.pkl"

    if not index_file.exists() or not metadata_file.exists():
        raise FileNotFoundError(
            "FAISS database not found. Upload a document first."
        )

    embeddings = get_embedding_model()

    vectorstore = FAISS.load_local(
        str(VECTORSTORE_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore


# ==========================================
# CREATE / UPDATE VECTOR DATABASE
# ==========================================

def create_or_update_vectorstore(chunks, source="unknown"):

    if not chunks:
        raise ValueError("No document chunks provided.")

    embeddings = get_embedding_model()

    # Load existing database or create a new one
    if (
        (VECTORSTORE_DIR / "index.faiss").exists()
        and (VECTORSTORE_DIR / "index.pkl").exists()
    ):
        vectorstore = load_vectorstore()
    else:
        vectorstore = None

    # Existing content from the same source
    existing_content = set()

    if vectorstore is not None:

        for doc_id in vectorstore.index_to_docstore_id.values():

            doc = vectorstore.docstore.search(doc_id)

            if (
                isinstance(doc, Document)
                and doc.metadata.get("source") == source
            ):
                existing_content.add(doc.page_content.strip())

    # Remove empty and duplicate chunks
    new_chunks = []
    seen_content = set(existing_content)

    for chunk in chunks:

        content = str(chunk).strip()

        if not content:
            continue

        if content in seen_content:
            continue

        seen_content.add(content)
        new_chunks.append(content)

    if not new_chunks:
        print(f"No new chunks to add for: {source}")
        return vectorstore

    # Create LangChain documents
    documents = [
        Document(
            page_content=chunk,
            metadata={
                "source": source,
                "chunk_id": index
            }
        )
        for index, chunk in enumerate(new_chunks)
    ]

    document_ids = [str(uuid4()) for _ in documents]

    # Add documents
    if vectorstore is not None:

        vectorstore.add_documents(
            documents=documents,
            ids=document_ids
        )

    else:

        vectorstore = FAISS.from_documents(
            documents=documents,
            embedding=embeddings,
            ids=document_ids
        )

    # Save database
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    vectorstore.save_local(str(VECTORSTORE_DIR))

    print(f"Added {len(documents)} new chunks from {source}")

    return vectorstore


# ==========================================
# SEARCH FAISS DATABASE
# ==========================================

def search_vectorstore(query, k=5, source=None):

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    vectorstore = load_vectorstore()

    total_vectors = vectorstore.index.ntotal

    if total_vectors == 0:
        return []

    # Search all available candidates before filtering
    search_kwargs = {
        "k": min(k, total_vectors),
        "fetch_k": total_vectors
    }

    # Optional source filtering
    if source:
        search_kwargs["filter"] = {
            "source": source
        }

    results = vectorstore.similarity_search(
        query,
        **search_kwargs
    )

    # Remove duplicate content
    unique_results = []
    seen_content = set()

    for doc in results:

        content = doc.page_content.strip()

        if content and content not in seen_content:

            seen_content.add(content)
            unique_results.append(doc)

    return unique_results


# ==========================================
# GET INDEXED DOCUMENT STATISTICS
# ==========================================

def get_indexed_sources():

    vectorstore = load_vectorstore()

    source_counts = Counter()

    for doc_id in vectorstore.index_to_docstore_id.values():

        doc = vectorstore.docstore.search(doc_id)

        if isinstance(doc, Document):

            source = doc.metadata.get(
                "source",
                "unknown"
            )

            source_counts[source] += 1

    return dict(source_counts)


# ==========================================
# TEST DATABASE
# ==========================================

if __name__ == "__main__":

    print("\nJARVIS FAISS DATABASE TEST")
    print("=" * 50)

    try:

        vectorstore = load_vectorstore()

        print("\nDATABASE STATISTICS")

        print("FAISS vectors:", vectorstore.index.ntotal)

        print("\nINDEXED SOURCES:")

        sources = get_indexed_sources()

        for source, count in sources.items():

            print(f"{source}: {count} chunks")

        print("\nSEARCH TEST:")

        results = search_vectorstore(
            "What does RAG stand for?",
            k=5
        )

        for index, doc in enumerate(results, start=1):

            print(f"\nRESULT {index}")

            print("SOURCE:", doc.metadata.get("source"))

            print("CONTENT:", doc.page_content[:500])

        print("\nSOURCE FILTER TEST:")

        filtered_results = search_vectorstore(
            "What does RAG stand for?",
            k=5,
            source="sample.txt"
        )

        print("RESULT COUNT:", len(filtered_results))

        for doc in filtered_results:

            print("\nSOURCE:", doc.metadata.get("source"))

            print("CONTENT:", doc.page_content)

        print("\nJARVIS FAISS TEST COMPLETED")

    except Exception as error:

        print("\nFAISS TEST FAILED:", str(error))
