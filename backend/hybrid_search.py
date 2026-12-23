
import re
from rank_bm25 import BM25Okapi
from backend.vectorstore import load_vectorstore


# ----------------------------------
# 1. Tokenization
# ----------------------------------

def tokenize(text: str):
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


# ----------------------------------
# 2. Load all documents
# ----------------------------------

def get_all_documents(vectorstore):

    docstore = vectorstore.docstore

    if not hasattr(docstore, "_dict"):
        raise RuntimeError("Unsupported FAISS docstore structure.")

    return list(docstore._dict.values())


# ----------------------------------
# 3. FAISS semantic search
# ----------------------------------

def faiss_search(vectorstore, query, top_k=5):

    total = vectorstore.index.ntotal

    if total == 0:
        return []

    return vectorstore.similarity_search(
        query,
        k=min(total, top_k)
    )


# ----------------------------------
# 4. BM25 keyword search
# ----------------------------------

def bm25_search(query, documents, top_k=5):

    if not documents:
        return []

    tokenized_documents = [
        tokenize(doc.page_content)
        for doc in documents
    ]

    bm25 = BM25Okapi(tokenized_documents)

    tokenized_query = tokenize(query)

    if not tokenized_query:
        return []

    scores = bm25.get_scores(tokenized_query)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    for index in ranked_indices:

        if scores[index] <= 0:
            continue

        results.append(documents[index])

        if len(results) >= top_k:
            break

    return results


# ----------------------------------
# 5. Document identity
# ----------------------------------

def get_document_id(doc):

    return (
        doc.metadata.get("source", "Unknown"),
        doc.metadata.get("chunk_id"),
        doc.page_content
    )


# ----------------------------------
# 6. Weighted Reciprocal Rank Fusion
# ----------------------------------

def weighted_reciprocal_rank_fusion(
    result_lists,
    weights=(0.30, 0.70),
    k=60
):

    scores = {}
    documents = {}

    for result_list, weight in zip(result_lists, weights):

        for rank, doc in enumerate(result_list):

            doc_id = get_document_id(doc)

            score = weight / (k + rank + 1)

            scores[doc_id] = scores.get(doc_id, 0) + score

            documents[doc_id] = doc

    ranked_ids = sorted(
        scores,
        key=lambda doc_id: scores[doc_id],
        reverse=True
    )

    return [
        documents[doc_id]
        for doc_id in ranked_ids
    ]


# ----------------------------------
# 7. Detect definition questions
# ----------------------------------

def extract_definition_term(query):

    patterns = [
        r"what does\s+([A-Z][A-Z0-9-]{1,})\s+stand for",
        r"meaning of\s+([A-Z][A-Z0-9-]{1,})",
        r"full form of\s+([A-Z][A-Z0-9-]{1,})"
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            query,
            re.IGNORECASE
        )

        if match:
            return match.group(1).upper()

    return None


# ----------------------------------
# 8. Definition-aware ranking
# ----------------------------------

def apply_definition_boost(query, documents):

    term = extract_definition_term(query)

    if not term:
        return documents

    matching_documents = []
    other_documents = []

    pattern = re.compile(
        rf"\b{re.escape(term)}\b\s+stands?\s+for\b",
        re.IGNORECASE
    )

    for doc in documents:

        content = doc.page_content

        if pattern.search(content):
            matching_documents.append(doc)
        else:
            other_documents.append(doc)

    # Put direct definition matches first.
    return matching_documents + other_documents


# ----------------------------------
# 9. Main Hybrid Search
# ----------------------------------

def hybrid_search(query: str, top_k: int = 5):

    vectorstore = load_vectorstore()

    total_vectors = vectorstore.index.ntotal

    if total_vectors == 0:
        return []

    all_documents = get_all_documents(vectorstore)

    faiss_results = faiss_search(
        vectorstore,
        query,
        top_k=max(top_k * 5, 20)
    )

    bm25_results = bm25_search(
        query,
        all_documents,
        top_k=max(top_k * 5, 20)
    )

    combined_results = weighted_reciprocal_rank_fusion(
        [faiss_results, bm25_results],
        weights=(0.30, 0.70)
    )

    # Apply definition-aware ranking.
    combined_results = apply_definition_boost(
        query,
        combined_results
    )

    return combined_results[:top_k]


# ----------------------------------
# 10. Testing
# ----------------------------------

if __name__ == "__main__":

    question = "What does RAG stand for?"

    print("\nJARVIS SMART HYBRID SEARCH")
    print("=" * 50)

    vectorstore = load_vectorstore()

    all_documents = get_all_documents(vectorstore)

    print(f"\nTotal FAISS vectors: {vectorstore.index.ntotal}")
    print(f"Total BM25 documents: {len(all_documents)}")

    print(f"\nQuestion: {question}")

    results = hybrid_search(question, top_k=5)

    print("\nSMART HYBRID SEARCH RESULTS")

    for index, doc in enumerate(results, start=1):

        print(f"\nRESULT {index}")
        print(f"Source: {doc.metadata.get('source', 'Unknown')}")
        print(f"Content: {doc.page_content[:400]}")

    print("\nSMART HYBRID SEARCH TEST COMPLETED")
