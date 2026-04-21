import math

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

llm = ChatOpenAI(
    model="openai/gpt-3.5-turbo",
    base_url="https://openrouter.ai/api/v1",
    temperature=0.7,
)

# Embeddings turn text into numbers so similar texts can be found.
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    base_url="https://openrouter.ai/api/v1",
)

documents = [
    Document(
        page_content="LangChain helps developers build apps with LLMs using prompts, chains, retrieval, and agents."
    ),
    Document(
        page_content="RAG means Retrieval-Augmented Generation. It retrieves useful information first and then gives that information to the model."
    ),
    Document(
        page_content="A vector store saves embeddings and makes it easier to search documents by meaning, not only exact keywords."
    ),
]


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
    return [doc for _, doc in scored_docs[:k]]

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using only the provided context. If the context is not enough, say you do not know.",
        ),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
    ]
)

chain = prompt | llm | StrOutputParser()

question = input("Ask a question about the documents: ")

retrieved_docs = retrieve_documents(question, documents, k=2)
context = "\n\n".join(doc.page_content for doc in retrieved_docs)

response = chain.invoke(
    {
        "context": context,
        "question": question,
    }
)

print("\nRetrieved context:")
print(context)

print("\nAnswer:")
print(response)
