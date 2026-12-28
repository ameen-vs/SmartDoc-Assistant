import json
from pathlib import Path
from typing import Dict, List

import requests
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from rag import OLLAMA_BASE_URL, RAGEngine

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"

app = Flask(__name__, template_folder=str(TEMPLATES_DIR))

# Initialize the RAG engine once at startup (auto_index builds the in-memory index)
rag = RAGEngine()
rag.warm_up(blocking=False)


def _check_ollama_status() -> Dict:
    """Query Ollama's /api/tags endpoint to check reachability and available models."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m.get("name") for m in resp.json().get("models", []) if m.get("name")]
        return {"reachable": True, "models": models}
    except requests.RequestException as exc:
        return {"reachable": False, "models": [], "error": str(exc)}


@app.route("/", methods=["GET"])
def home():
    """Lightweight root endpoint confirming the API is running."""
    return jsonify(
        {
            "service": "SmartDoc Assistant API",
            "status": "running",
            "endpoints": ["/", "/health", "/ask", "/reload", "/chat"],
        }
    )


@app.route("/health", methods=["GET"])
def health():
    """Return system health, Ollama reachability, available models, and indexed chunk count."""
    ollama_info = _check_ollama_status()
    status_code = 200 if ollama_info["reachable"] else 503

    return (
        jsonify(
            {
                "status": "ok" if ollama_info["reachable"] else "degraded",
                "ollama_reachable": ollama_info["reachable"],
                "models": ollama_info["models"],
                "indexed_chunks": len(rag.chunks),
            }
        ),
        status_code,
    )


@app.route("/ask", methods=["POST"])
def ask():
    """Answer a user question using the local RAG engine."""
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()

    if not question:
        return jsonify({"error": "Le champ 'question' est requis et ne peut pas être vide."}), 400

    try:
        result = rag.answer(question)
    except requests.RequestException as exc:
        return jsonify({"error": f"Impossible de contacter Ollama : {exc}"}), 502

    # Deduplicate source filenames while preserving relevance order
    sources: List[str] = []
    for passage in result["sources"]:
        name = passage["source"]
        if name not in sources:
            sources.append(name)

    return jsonify(
        {
            "question": question,
            "answer": result["answer"],
            "sources": sources,
        }
    )


@app.route("/ask_stream", methods=["POST"])
def ask_stream():
    """Stream a RAG answer using Server-Sent Events (SSE)."""
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()

    if not question:
        return jsonify({"error": "Le champ 'question' est requis et ne peut pas être vide."}), 400

    def event_stream():
        try:
            for event in rag.ask_stream(question):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)}, ensure_ascii=False)}\n\n"

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/reload", methods=["POST"])
def reload_documents():
    """Re-read documents/ and rebuild the in-memory embeddings index."""
    try:
        chunk_count = rag.reload()
        file_count = len(list(rag.documents_dir.glob("*.txt")))
        return jsonify(
            {
                "status": "reloaded",
                "files": file_count,
                "chunks": chunk_count,
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Échec de la réindexation : {exc}"}), 500


@app.route("/chat", methods=["GET"])
def chat():
    """Serve the simple web chat UI."""
    return render_template("index.html")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
