from pathlib import Path
from typing import List, Dict

DOCUMENTS_DIR = Path(__file__).resolve().parent / "documents"
CHUNK_SIZE = 420
CHUNK_OVERLAP = 60


def split_text_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """Split text into overlapping chunks (~300-500 chars), keeping headings with their paragraphs."""
    raw_blocks = [block.strip() for block in text.split("\n\n") if block.strip()]
    chunks: List[str] = []

    for block in raw_blocks:
        if len(block) <= chunk_size:
            chunks.append(block)
            continue

        start = 0
        while start < len(block):
            end = min(start + chunk_size, len(block))
            if end < len(block):
                space_idx = block.rfind(" ", start, end)
                if space_idx > start + overlap:
                    end = space_idx
            piece = block[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= len(block):
                break
            next_start = max(end - overlap, start + 1)
            # Snap forward to the start of the next whole word
            space_idx = block.find(" ", next_start)
            if space_idx != -1 and space_idx < end:
                next_start = space_idx + 1
            start = next_start

    return chunks


def load_and_chunk_documents(
    documents_dir: Path = DOCUMENTS_DIR,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, str]]:
    """Read all .txt files from documents_dir and return list of {'source', 'text'} chunks."""
    all_chunks: List[Dict[str, str]] = []
    for file_path in sorted(documents_dir.glob("*.txt")):
        content = file_path.read_text(encoding="utf-8")
        for chunk in split_text_into_chunks(content, chunk_size=chunk_size, overlap=overlap):
            all_chunks.append({"source": file_path.name, "text": chunk})
    return all_chunks


def main() -> None:
    chunks = load_and_chunk_documents()
    print(f"Total chunks: {len(chunks)}")
    print("-" * 60)
    for idx, chunk in enumerate(chunks, start=1):
        preview = chunk["text"].replace("\n", " ")
        if len(preview) > 160:
            preview = preview[:160] + "..."
        print(f"[{idx}] source={chunk['source']} ({len(chunk['text'])} chars)")
        print(f"    {preview}")


if __name__ == "__main__":
    main()
