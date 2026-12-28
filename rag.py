import json
import threading
from pathlib import Path
from typing import Dict, Generator, List, Optional

import numpy as np
import requests

from chunker import DOCUMENTS_DIR, load_and_chunk_documents

OLLAMA_BASE_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2:1b"
TOP_K = 3
KEEP_ALIVE = "30m"
GENERATION_OPTIONS = {
    "num_ctx": 2048,
    "num_predict": 220,
    "temperature": 0.2,
}


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D numpy vectors."""
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


class RAGEngine:
    def __init__(
        self,
        documents_dir: Path = DOCUMENTS_DIR,
        base_url: str = OLLAMA_BASE_URL,
        embed_model: str = EMBED_MODEL,
        llm_model: str = LLM_MODEL,
        auto_index: bool = True,
    ) -> None:
        self.documents_dir = Path(documents_dir)
        self.base_url = base_url.rstrip("/")
        self.embed_model = embed_model
        self.llm_model = llm_model
        self.chunks: List[Dict[str, str]] = []
        self.embeddings: Optional[np.ndarray] = None
        self.session = requests.Session()

        if auto_index:
            self.reload()

    def warm_up(self, blocking: bool = False) -> None:
        """Pre-load the LLM into memory so the first question responds faster."""
        def _run() -> None:
            try:
                self.session.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": self.llm_model,
                        "prompt": "",
                        "stream": False,
                        "keep_alive": KEEP_ALIVE,
                        "options": GENERATION_OPTIONS,
                    },
                    timeout=30,
                )
            except requests.RequestException:
                pass

        if blocking:
            _run()
        else:
            threading.Thread(target=_run, daemon=True).start()

    def embed_text(self, text: str) -> np.ndarray:
        """Generate an embedding vector using Ollama's /api/embeddings endpoint."""
        response = self.session.post(
            f"{self.base_url}/api/embeddings",
            json={
                "model": self.embed_model,
                "prompt": text,
                "keep_alive": KEEP_ALIVE,
            },
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        if "embedding" not in data:
            raise ValueError(f"Unexpected response from /api/embeddings: {data}")
        return np.array(data["embedding"], dtype=np.float32)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for all texts in a single /api/embed request."""
        response = self.session.post(
            f"{self.base_url}/api/embed",
            json={
                "model": self.embed_model,
                "input": texts,
                "keep_alive": KEEP_ALIVE,
            },
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        if "embeddings" not in data:
            raise ValueError(f"Unexpected response from /api/embed: {data}")
        return np.array(data["embeddings"], dtype=np.float32)

    def reload(self) -> int:
        """Re-read documents/ and rebuild the in-memory embeddings index."""
        print(f"[RAG] Chargement et découpage des documents depuis {self.documents_dir}...")
        chunks = load_and_chunk_documents(documents_dir=self.documents_dir)

        if not chunks:
            self.chunks = []
            self.embeddings = None
            print("[RAG] Aucun document .txt trouvé. Index vide.")
            return 0

        print(f"[RAG] Génération des embeddings ({self.embed_model}) en batch pour {len(chunks)} chunks...")
        texts = [chunk["text"] for chunk in chunks]
        matrix = self.embed_batch(texts)

        self.chunks = chunks
        self.embeddings = matrix
        print(f"[RAG] Dimension du vecteur d'embedding : {matrix.shape[1]}")
        print(
            f"[RAG] Indexation terminée : {len(self.chunks)} chunks "
            f"(matrice {self.embeddings.shape})."
        )
        return len(self.chunks)

    def retrieve(self, question: str, top_k: int = TOP_K) -> List[Dict]:
        """Return the top_k most relevant chunks for the given question."""
        if not self.chunks or self.embeddings is None:
            return []

        query_vec = self.embed_text(question)
        scored = []
        for idx, chunk in enumerate(self.chunks):
            score = cosine_similarity(query_vec, self.embeddings[idx])
            scored.append(
                {
                    "source": chunk["source"],
                    "text": chunk["text"],
                    "score": round(score, 4),
                }
            )

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    def build_prompt(self, question: str, passages: List[Dict]) -> str:
        """Build a strict French RAG prompt injecting retrieved passages as context."""
        context_blocks = [
            f"[Source : {p['source']} | Score : {p['score']:.4f}]\n{p['text']}"
            for p in passages
        ]
        context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(Aucun contexte disponible)"

        return (
            "Tu es SmartDoc Assistant, un assistant de questions-réponses basé sur des documents.\n"
            "Consignes STRICTES :\n"
            "1. Réponds UNIQUEMENT en français.\n"
            "2. Utilise EXCLUSIVEMENT les informations contenues dans le contexte fourni ci-dessous.\n"
            "3. N'invente rien et n'utilise aucune connaissance extérieure au contexte.\n"
            "4. Si la réponse ne figure pas explicitement dans le contexte, réponds clairement : "
            "\"Cette information n'est pas disponible dans les documents fournis.\"\n\n"
            f"Contexte :\n{context}\n\n"
            f"Question : {question}\n\n"
            "Réponse :"
        )

    def generate(self, prompt: str) -> str:
        """Send a prompt to Ollama's /api/generate endpoint and return the text response."""
        response = self.session.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.llm_model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": KEEP_ALIVE,
                "options": GENERATION_OPTIONS,
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()

    def answer(self, question: str, top_k: int = TOP_K) -> Dict:
        """Retrieve relevant passages and generate a grounded French answer."""
        passages = self.retrieve(question, top_k=top_k)
        prompt = self.build_prompt(question, passages)
        reply = self.generate(prompt)
        return {
            "question": question,
            "answer": reply,
            "sources": passages,
        }

    def ask(self, question: str, top_k: int = TOP_K) -> Dict:
        """Alias for answer(), returning {question, answer, sources}."""
        return self.answer(question, top_k=top_k)

    def ask_stream(self, question: str, top_k: int = TOP_K) -> Generator[Dict, None, None]:
        """Yield deduplicated sources first, then stream LLM response tokens."""
        passages = self.retrieve(question, top_k=top_k)
        unique_sources: List[str] = []
        for p in passages:
            if p["source"] not in unique_sources:
                unique_sources.append(p["source"])
        yield {"type": "sources", "sources": unique_sources}

        prompt = self.build_prompt(question, passages)
        with self.session.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.llm_model,
                "prompt": prompt,
                "stream": True,
                "keep_alive": KEEP_ALIVE,
                "options": GENERATION_OPTIONS,
            },
            stream=True,
            timeout=120,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                payload = json.loads(line)
                token = payload.get("response", "")
                if token:
                    yield {"type": "token", "token": token}
                if payload.get("done"):
                    break
        yield {"type": "done"}


def main() -> None:
    test_questions = [
        "Quelle est la différence entre un Data Lake et un Data Warehouse ?",
        "Quelle est la recette des crêpes ?",
    ]

    try:
        engine = RAGEngine()
    except requests.RequestException as exc:
        print(f"[Erreur] Impossible de contacter Ollama à {OLLAMA_BASE_URL} : {exc}")
        return

    for i, question in enumerate(test_questions, start=1):
        print(f"\n{'=' * 70}")
        print(f"Test {i} : {question}")
        print(f"{'=' * 70}")
        try:
            result = engine.answer(question)
        except requests.RequestException as exc:
            print(f"[Erreur] Échec de la requête Ollama : {exc}")
            continue

        print("\nPassages récupérés (Top 3) :")
        for rank, src in enumerate(result["sources"], start=1):
            snippet = src["text"].replace("\n", " ")
            if len(snippet) > 120:
                snippet = snippet[:120] + "..."
            print(f"  {rank}. [{src['source']}] (score={src['score']:.4f}) {snippet}")

        print("\nRéponse :")
        print(result["answer"])


if __name__ == "__main__":
    main()
