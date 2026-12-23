
from backend.reranker import rerank_documents
from backend.fusion_rag import fusion_search


def evaluate_retrieval(
    question: str,
    documents: list,
    relevance_threshold: float = -5.0,
    top_k: int = 3
):
    """Evaluate document relevance using Cross-Encoder."""

    if not documents:
        return {
            "status": "irrelevant",
            "documents": [],
            "scores": []
        }

    results = rerank_documents(
        question,
        documents,
        top_k=len(documents)
    )

    relevant_results = [
        result for result in results
        if result["score"] >= relevance_threshold
    ]

    selected_results = relevant_results[:top_k]

    selected_documents = [
        result["document"]
        for result in selected_results
    ]

    scores = [
        result["score"]
        for result in results
    ]

    if not relevant_results:
        status = "irrelevant"

    elif len(relevant_results) < min(top_k, len(results)):
        status = "partially_relevant"

    else:
        status = "relevant"

    return {
        "status": status,
        "documents": selected_documents,
        "scores": scores
    }


def corrective_retrieval(
    question: str,
    top_k: int = 3,
    relevance_threshold: float = -5.0
):
    """
    Fusion RAG + Cross-Encoder + CRAG.

    Retrieve documents using Fusion RAG.
    Evaluate relevance and retry if necessary.
    """

    print("\nJARVIS FUSION + CORRECTIVE RETRIEVAL")
    print("=" * 55)

    # First retrieval using Fusion RAG
    fusion_results = fusion_search(
        question,
        top_k=15,
        num_queries=4
    )

    documents = [
        result["document"]
        for result in fusion_results
    ]

    result = evaluate_retrieval(
        question,
        documents,
        relevance_threshold,
        top_k
    )

    print("\nInitial retrieval status:", result["status"])

    if result["status"] == "relevant":
        return result

    print("\nInsufficient relevance detected.")
    print("Starting corrective Fusion retrieval...")

    corrected_query = (
        f"{question} explanation facts details"
    )

    corrected_results = fusion_search(
        corrected_query,
        top_k=30,
        num_queries=4
    )

    corrected_documents = [
        item["document"]
        for item in corrected_results
    ]

    # Combine initial and corrected candidates
    combined_documents = []
    seen = set()

    for doc in documents + corrected_documents:

        key = (
            doc.metadata.get("source", ""),
            doc.page_content
        )

        if key not in seen:
            seen.add(key)
            combined_documents.append(doc)

    # Evaluate using the original question
    corrected_result = evaluate_retrieval(
        question,
        combined_documents,
        relevance_threshold,
        top_k
    )

    print(
        "Corrected retrieval status:",
        corrected_result["status"]
    )

    return corrected_result


if __name__ == "__main__":

    question = "What does RAG stand for?"

    result = corrective_retrieval(
        question,
        top_k=3
    )

    print("\nFINAL RETRIEVAL RESULT")
    print("=" * 55)

    print("Status:", result["status"])

    print(
        "Selected documents:",
        len(result["documents"])
    )

    for index, doc in enumerate(
        result["documents"],
        start=1
    ):

        print(f"\nRESULT {index}")

        print(
            "Source:",
            doc.metadata.get("source", "Unknown")
        )

        print("Content:", doc.page_content[:300])

    print("\nFUSION + CRAG TEST COMPLETED")
