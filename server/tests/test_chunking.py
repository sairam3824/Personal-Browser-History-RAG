from bhrag.chunking import chunk_text, tokenize


def test_chunking_respects_window_and_overlap() -> None:
    text = " ".join(f"token{i}" for i in range(700))
    chunks = chunk_text(text, chunk_size=128, overlap=16)

    assert len(chunks) > 1
    assert all(chunk.token_count <= 128 for chunk in chunks)
    assert tokenize(chunks[0].text)[112:] == tokenize(chunks[1].text)[:16]
