
from rag_app.config import OLLAMA_MODEL, OLLAMA_BASE_URL
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
)

context = """
4. Sick leave

Employees may use up to 8 working days of sick leave
per calendar year.

If an employee is absent for more than two consecutive
working days due to illness, supporting medical
documentation may be requested, subject to applicable
law and company procedures.
"""

question = "What is the sick leave policy?"

prompt = f"""
Answer the user's question using only the information
provided below.

Question:
{question}

Context:
{context}

Give a direct and concise answer.
Do not say information is missing when it is available.
"""

response = llm.invoke(prompt)

print("\n========== MODEL RESPONSE ==========")
print(response.content)
print("===================================")
