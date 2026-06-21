from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

load_dotenv()

llm = ChatOpenAI(model='gpt-4.1-mini',temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system","you are a witty assistant who explains things simply"),
    ("human","explain {topic} in 3 sentences,using fun analogy")
])

parser = StrOutputParser()

chain = prompt | llm | parser

if __name__ == "__main__":
    topic = input("Enter a topic to explain:")
    result = chain.invoke({"topic":topic})
    print("\n --- Explanation ---\n")
    print(result)