import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
 
KNOWLEDGE_FILE = "knowledge.txt"

if not os.path.exists(KNOWLEDGE_FILE):
    with open(KNOWLEDGE_FILE,"w") as f:
        f.write(
            "The organization provides employees with a structured leave program intended to support personal well-being, family responsibilities, professional development, and unforeseen circumstances. All leave requests should be submitted through the designated employee management system whenever reasonably possible. Approval of leave is subject to operational requirements, staffing considerations, and compliance with applicable employment regulations. Employees are encouraged to discuss extended absences with their supervisors in advance to minimize disruption to business activities and ensure appropriate workload planning."

            "Annual paid leave is accrued on a monthly basis according to an employee's grade, tenure, and employment classification. Accrued leave may be carried forward into the subsequent calendar year up to the maximum threshold established by the organization. Any balance exceeding the permitted carryover limit may be forfeited unless an exception is approved by Human Resources due to documented business necessity or other extraordinary circumstances. Employees are responsible for monitoring their leave balances and scheduling time off in a manner that supports both personal needs and departmental objectives."

            "Employees who are unable to work due to illness, injury, or medical appointments may utilize sick leave in accordance with established guidelines. Supervisors may request supporting documentation for absences exceeding a specified duration or in situations involving repeated unscheduled leave patterns. The organization reserves the right to require a fitness-for-duty certification before an employee returns to work following a prolonged medical absence. Misrepresentation of medical circumstances may result in disciplinary action, including potential revocation of leave-related benefits."

            "Family and caregiving leave may be granted for events including the birth, adoption, foster placement, or serious health condition of an eligible family member. Depending on jurisdictional requirements and organizational policies, such leave may be provided on a paid, partially paid, or unpaid basis. Employees seeking family-related leave should provide reasonable notice and any required supporting documentation. Human Resources will evaluate eligibility based on applicable laws, employment status, and the specific circumstances presented."

            "Emergency leave may be approved when employees encounter unexpected events that significantly affect their ability to perform work duties. Examples include natural disasters, urgent legal obligations, transportation disruptions, or other exceptional situations beyond the employee's control. Requests for emergency leave will be reviewed individually, taking into account the nature of the event, available evidence, and operational impact. The organization may authorize alternative work arrangements when feasible as a substitute for extended absence."

            "The company periodically reviews and updates its leave provisions to reflect evolving business requirements, workforce expectations, and regulatory developments. Employees will be notified of material policy changes through official communication channels. Interpretation of leave-related provisions remains the responsibility of Human Resources, whose determinations shall generally be considered final unless otherwise specified by law or collective agreement. Failure to comply with leave procedures may affect eligibility for future leave approvals and could lead to corrective action where appropriate"
        )

loader = TextLoader(KNOWLEDGE_FILE)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap = 50)
chunks = splitter.split_documents(docs)

embeedings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma.from_documents(chunks,embeedings)

retriever = vectorstore.as_retriever(search_kwargs={"k":3})

def format_docs(retriever_docs):
    return"/n/n".join(doc.page_content for doc in retriever_docs)

prompt = ChatPromptTemplate.from_template(
    "Answer the question using only the context below. "
    "If the answer isn't in the context, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)

llm = ChatOpenAI(model='gpt-4.1-mini',temperature=0)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
 
if __name__ == "__main__":
    print(f"Loaded and indexed '{KNOWLEDGE_FILE}'. Ask away (type 'exit' to quit).\n")
    while True:
        question = input("Question: ")
        if question.lower() in ("exit", "quit"):
            break
        answer = rag_chain.invoke(question)
        print("Answer:", answer, "\n")