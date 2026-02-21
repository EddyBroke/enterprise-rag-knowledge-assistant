def build_prompt(query, retrieved_chunks):
    context = "\n\n".join(retrieved_chunks)

    return f"""
You are an enterprise knowledge assistant.
Answer ONLY from the provided context.
If answer not found, say "Not found in document."

Context:
{context}

Question:
{query}

Provide:
1. Clear answer
2. Citations from context
"""