import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2"

QUESTIONS = [
    "Qu'est-ce que l'intelligence artificielle ?",
    "Explique le fonctionnement du Deep Learning.",
    "Quelle est la différence entre une IA générative et une IA discriminative ?",
]


def ask_ollama(prompt: str, model: str = MODEL) -> str:
    response = requests.post(
        OLLAMA_URL,
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=120,
    )
    response.raise_for_status()
    return response.json().get("response", "").strip()


def main() -> None:
    for i, question in enumerate(QUESTIONS, start=1):
        print(f"\n{'=' * 60}")
        print(f"Question {i}: {question}")
        print(f"{'=' * 60}")
        try:
            answer = ask_ollama(question)
            print(answer)
        except requests.RequestException as exc:
            print(f"[Error] Could not reach Ollama at {OLLAMA_URL}: {exc}")


if __name__ == "__main__":
    main()
