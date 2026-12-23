
from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

print("Loading JARVIS Cross-Encoder model...")

reranker_model = CrossEncoder(MODEL_NAME)

print("Cross-Encoder model loaded successfully!")


def rerank_documents(
    question: str,
    documents: list,
    top_k: int = 3
):
    """Rerank retrieved documents using Cross-Encoder."""

    if not documents:
        return []

    pairs = [
        [question, doc.page_content]
        for doc in documents
    ]

    scores = reranker_model.predict(pairs)

    scored_documents = list(zip(documents, scores))

    scored_documents.sort(
        key=lambda item: float(item[1]),
        reverse=True
    )

    results = []

    for doc, score in scored_documents[:top_k]:
        results.append({
            "document": doc,
            "score": float(score)
        })

    return results


if __name__ == "__main__":

    from backend.hybrid_search import hybrid_search

    question = "What does RAG stand for?"

    print("\nJARVIS CROSS-ENCODER RERANKING")
    print("=" * 50)

    documents = hybrid_search(
        question,
        top_k=15
    )

    print(f"\nRetrieved candidates: {len(documents)}")

    results = rerank_documents(
        question,
        documents,
        top_k=5
    )

    print("\nRERANKED RESULTS")
    print("=" * 50)

    for index, result in enumerate(results, start=1):

        doc = result["document"]

        print(f"\nRESULT {index}")
        print(f"Source: {doc.metadata.get('source', 'Unknown')}")
        print(f"Relevance Score: {result['score']:.4f}")
        print(f"Content:\n{doc.page_content[:500]}")

    print("\nCROSS-ENCODER TEST COMPLETED")
