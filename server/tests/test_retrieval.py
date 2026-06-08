from bhrag.retrieval import HybridRetriever


def test_hybrid_retrieval_prioritizes_relevant_quantization_article(populated_service, passphrase) -> None:
    retriever = HybridRetriever(
        storage=populated_service.storage,
        vector_store=populated_service.vector_store,
        embedder=populated_service.embedder,
        reranker=populated_service.reranker,
    )

    results = retriever.retrieve(
        passphrase=passphrase,
        query="What did I read about LoRA quantization and QLoRA?",
        top_k=3,
    )

    assert results
    assert results[0].title == "LoRA Quantization in Practice"
