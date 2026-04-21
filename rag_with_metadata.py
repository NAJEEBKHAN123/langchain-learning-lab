import math
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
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


def retrieve_documents(query, docs, k=2):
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
            "You must answer only from the provided context. If the context does not contain the answer, reply exactly: I do not know based on the provided context.",
        ),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
    ]
)

chain = prompt | llm | StrOutputParser()

file_path = Path("notes.txt")

if not file_path.exists():
    print("File not found: notes.txt")
    print("Create a file named notes.txt in this folder and add some text to it.")
    raise SystemExit(1)

text = file_path.read_text(encoding="utf-8")
text_chunks = split_text(text, chunk_size=300, overlap=50)

documents = []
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

question = input("Ask a question about notes.txt: ")

retrieved_results = retrieve_documents(question, documents, k=2)
retrieved_docs = [doc for _, doc in retrieved_results]
context = "\n\n".join(doc.page_content for doc in retrieved_docs)

response = chain.invoke(
    {
        "context": context,
        "question": question,
    }
)

print("\nRetrieved chunks:")
for score, doc in retrieved_results:
    print(
        f"source={doc.metadata['source']} chunk={doc.metadata['chunk_number']} score={score:.4f}"
    )

print("\nRetrieved context:")
print(context)

print("\nAnswer:")
print(response)
