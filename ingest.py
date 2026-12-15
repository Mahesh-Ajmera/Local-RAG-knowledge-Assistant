"""Command-line document ingestion entry point."""

from rag_app.ingestion import load_all_documents, split_documents
from rag_app.vector_store import index_documents, collection_count

def main():
    print("\n=== LOCAL RAG DOCUMENT INGESTION ===")
    documents = load_all_documents()

    if not documents:
        print("No PDF, DOCX or TXT files found in data/documents/.")
        print("Add documents to that folder and run this command again.")
        return

    chunks = split_documents(documents)
    print(f"\nLoaded document units: {len(documents)}")
    print(f"Generated text chunks: {len(chunks)}")

    indexed = index_documents(chunks)
    print(f"Chunks submitted to Chroma: {indexed}")
    print(f"Total chunks currently in Chroma: {collection_count()}")
    print("\nIngestion complete.")

if __name__ == "__main__":
    main()
