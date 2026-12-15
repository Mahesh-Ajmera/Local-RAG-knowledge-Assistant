"""Simple terminal interface for testing the RAG pipeline."""

from rag_app.graph import ask_question

def main():
    print("Local RAG Assistant. Type 'exit' to quit.")
    while True:
        question = input("\nYour question: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        try:
            result = ask_question(question)
            print("\nANSWER:\n", result["answer"])
            print("\nSOURCES:")
            for source in result.get("sources", []):
                print("-", source["source"], "page:", source["page"], "distance:", source["distance"])
        except Exception as exc:
            print("ERROR:", exc)

if __name__ == "__main__":
    main()
