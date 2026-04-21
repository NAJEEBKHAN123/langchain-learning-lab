import math
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

llm = ChatOpenAI(
    model="openai/gpt-3.5-turbo",
    base_url="https://openrouter.ai/api/v1",
    temperature=0.2,
)

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    base_url="https://openrouter.ai/api/v1",
)


def split_text(text, chunk_size=300, overlap=50):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks


def cosine_similarity(vector_a, vector_b):
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def retrieve_documents(query, docs, k=3):
    query_vector = embeddings.embed_query(query)
    scored_docs = []

    for doc in docs:
        doc_vector = embeddings.embed_query(doc.page_content)
        score = cosine_similarity(query_vector, doc_vector)
        scored_docs.append((score, doc))

    scored_docs.sort(key=lambda item: item[0], reverse=True)
    return scored_docs[:k]


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. Use the chat history for conversation flow, but answer only from the provided context. If the context does not contain the answer, reply exactly: I do not know based on the provided context.",
        ),
        MessagesPlaceholder(variable_name="history"),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
    ]
)

chain = prompt | llm | StrOutputParser()

text_files = list(Path(".").glob("*.txt"))

if not text_files:
    print("No .txt files found in this folder.")
    print("Create one or more .txt files, then run this script again.")
    raise SystemExit(1)

documents = []

for file_path in text_files:
    text = file_path.read_text(encoding="utf-8")
    text_chunks = split_text(text, chunk_size=300, overlap=50)

    for index, chunk in enumerate(text_chunks, start=1):
        documents.append(
            Document(
                page_content=chunk,
                metadata={
                    "source": file_path.name,
                    "chunk_number": index,
                },
            )
        )

history = InMemoryChatMessageHistory()

print("Conversational RAG started. Type 'exit' to stop.")

while True:
    question = input("You: ")

    if question.lower() == "exit":
        print("Chat ended.")
        break

    retrieved_results = retrieve_documents(question, documents, k=3)
    retrieved_docs = [doc for _, doc in retrieved_results]
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)

    response = chain.invoke(
        {
            "history": history.messages,
            "context": context,
            "question": question,
        }
    )

    print("\nRetrieved chunks:")
    for score, doc in retrieved_results:
        print(
            f"source={doc.metadata['source']} chunk={doc.metadata['chunk_number']} score={score:.4f}"
        )

    print(f"\nAI: {response}\n")

    history.add_user_message(question)
    history.add_ai_message(response)
