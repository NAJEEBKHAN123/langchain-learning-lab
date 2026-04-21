from dotenv import load_dotenv
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    model="openai/gpt-3.5-turbo",
    base_url="https://openrouter.ai/api/v1",
    temperature=0.7,
)

# This prompt has a slot for old conversation messages.
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful teacher who explains things simply."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ]
)

chain = prompt | llm | StrOutputParser()

# InMemoryChatMessageHistory keeps the conversation in memory for this run.
history = InMemoryChatMessageHistory()

print("Memory chat started. Type 'exit' to stop.")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Chat ended.")
        break

    response = chain.invoke(
        {
            "input": user_input,
            "history": history.messages,
        }
    )

    print(f"AI: {response}")

    history.add_user_message(user_input)
    history.add_ai_message(response)
