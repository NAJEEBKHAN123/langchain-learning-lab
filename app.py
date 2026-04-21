from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    model="openai/gpt-3.5-turbo",
    base_url="https://openrouter.ai/api/v1",
    temperature=0.7,
)

# Chat prompt with separate system and human messages.
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful teacher who explains things simply."),
        ("human", "Explain {topic} in simple words for a beginner."),
    ]
)

chain = prompt | llm | StrOutputParser()

topic = input("Enter a topic: ")

response = chain.invoke({"topic": topic})

print(response)
