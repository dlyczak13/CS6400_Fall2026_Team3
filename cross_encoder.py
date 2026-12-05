from sentence_transformers import CrossEncoder
from retrievers import SearchResult

"""
Uses the CrossEncoder from sentence_transformers to rerank the given documents based
on its relevance to the given query
"""
def cross_encode(query: str, docs: list[SearchResult]) -> dict[str, float]:
    # Initialize the pretrained reranker
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Get a list of chunks to use for the cross encoder
    chunks = [[doc.chunk['chunk_text'][:255]] for doc in docs]
    print(chunks[0][0])
    print(query)

    # Create the pairs for the reranker to use
    pairs = [[query, chunk[0]] for chunk in chunks]
    # pairs = {query: chunk[0] for chunk in chunks} 

    # Score the pairs based on relevance
    scores = reranker.predict(pairs)

    # Sort the documents by relevance
    ranked_docs = sorted(
        zip(docs, scores),
        key=lambda x: x[1],
        reverse=True
    )

    # Returned the reranked documents
    return ranked_docs
