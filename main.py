import ollama
from ingest import load_pdf, chunk_text
from retrieve import create_embeddings, build_faiss_index, search
from prompt import build_prompt

def call_llm(prompt):
    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )
    return response["message"]["content"]

def main():
    pdf_path = input("Enter PDF path: ")

    print("Loading PDF...")
    text = load_pdf(pdf_path)

    print("Chunking...")
    chunks = chunk_text(text)

    print("Creating embeddings...")
    embeddings = create_embeddings(chunks)

    print("Building FAISS index...")
    index = build_faiss_index(embeddings)

    while True:
        query = input("\nAsk a question (or type exit): ")
        if query.lower() == "exit":
            break

        retrieved = search(query, chunks, index)
        prompt = build_prompt(query, retrieved)

        answer = call_llm(prompt)
        print("\n--- ANSWER ---\n")
        print(answer)

if __name__ == "__main__":
    main()