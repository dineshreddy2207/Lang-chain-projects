from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
import uuid

load_dotenv()

llm = ChatOpenAI(model='gpt-4.1-mini',temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system","you are an friendly,concise assistant"),
    MessagesPlaceholder(variable_name="history"),
    ("human","{input}"),
])

parser = StrOutputParser()

chain = prompt | llm | parser

store: dict[str, InMemoryChatMessageHistory] = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

chatbot = RunnableWithMessageHistory(chain,get_session_history,input_messages_key="input",history_messages_key="history")

if __name__ == "__main__":
    session_id = str(uuid.uuid4())
    print("Chatbot ready. Type 'exit' to quit.\n")

    while True:
        user_input = input("you: ")
        if user_input.lower() in ("exit","quit"):
            break

        response = chatbot.invoke({"input": user_input}, config={"configurable": {"session_id": session_id}},)
        print(session_id)
        print("Bot:", response, "\n")

