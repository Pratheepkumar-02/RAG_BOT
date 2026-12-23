
import os
import re

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from backend.hybrid_search import hybrid_search


load_dotenv()


def get_llm():

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not found in .env"
        )

    model_name = os.getenv(
        "OPENAI_MODEL",
        "gpt-4o-mini"
    )

    return ChatOpenAI(
        model=model_name,
        api_key=api_key,
        temperature=0
    )


def generate_search_queries(
    question: str,
    llm,
    num_queries: int = 4
):
    """Generate alternative search queries."""

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are JARVIS Fusion RAG query generator.

            Generate alternative search queries for
            retrieving relevant document information.

            Rules:
            - Preserve the original meaning.
            - Use different wording and terminology.
            - Include the original question.
            - Generate exactly the requested number
              of alternative queries.
            - Return one query per line.
            - Do not add numbering or explanations.
            """
        ),
        (
            "human",
            """
            Original question:
            {question}

            Number of alternative queries:
            {num_queries}
            """
        )
    ])

    response = (prompt | llm).invoke({
        "question": question,
        "num_queries": num_queries
    })

    output = response.content

    if isinstance(output, list):
        output = " ".join(str(item) for item in output)

    queries = [
        re.sub(r"^\s*[-*\d.)]+\s*", "", line).strip()
        for line in output.splitlines()
        if line.strip()
    ]

    queries = [
        query for query in queries
        if query
    ]

    # Include original question
    all_queries = [question] + queries[:num_queries]

    # Remove duplicate queries
    unique_queries = list(dict.fromkeys(all_queries))

    return unique_queries


def reciprocal_rank_fusion(
    ranked_lists: list,
    k: int = 60
):
    """Combine ranked document lists using RRF."""

    scores = {}
    documents = {}

    for ranked_list in ranked_lists:

        for rank, doc in enumerate(
            ranked_list,
            start=1
        ):

            doc_id = (
                doc.metadata.get("source", ""),
                doc.page_content
            )

            scores[doc_id] = (
                scores.get(doc_id, 0)
                + 1 / (k + rank)
            )

            documents[doc_id] = doc

    sorted_ids = sorted(
        scores,
        key=lambda item: scores[item],
        reverse=True
    )

    return [
        {
            "document": documents[doc_id],
            "score": scores[doc_id]
        }
        for doc_id in sorted_ids
    ]


def fusion_search(
    question: str,
    top_k: int = 5,
    num_queries: int = 4
):
    """Perform multi-query retrieval and RRF."""

    print("\nJARVIS FUSION RAG")
    print("=" * 55)

    llm = get_llm()

    queries = generate_search_queries(
        question,
        llm,
        num_queries
    )

    print("\nGENERATED SEARCH QUERIES")
    print("-" * 55)

    ranked_lists = []

    for index, query in enumerate(
        queries,
        start=1
    ):

        print(f"{index}. {query}")

        documents = hybrid_search(
            query,
            top_k=10
        )

        ranked_lists.append(documents)

    fused_results = reciprocal_rank_fusion(
        ranked_lists
    )

    return fused_results[:top_k]


if __name__ == "__main__":

    question = "What does RAG stand for?"

    results = fusion_search(
        question,
        top_k=5,
        num_queries=4
    )

    print("\nFUSION SEARCH RESULTS")
    print("=" * 55)

    for index, result in enumerate(
        results,
        start=1
    ):

        doc = result["document"]

        print(f"\nRESULT {index}")

        print(
            "Source:",
            doc.metadata.get("source", "Unknown")
        )

        print(
            "RRF Score:",
            round(result["score"], 6)
        )

        print(
            "Content:",
            doc.page_content[:300]
        )

    print("\nFUSION RAG TEST COMPLETED")
