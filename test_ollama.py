
# Import ChatOllama from LangChain
from langchain_ollama import ChatOllama

# Initialize our locally running LLM
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# Define a sample question
question = "Explain Retrieval Augmented Generation in simple terms."

# Send the question to the local LLM
response = llm.invoke(question)

# Display the generated response
print("\nLLM RESPONSE:")
print(response.content)
