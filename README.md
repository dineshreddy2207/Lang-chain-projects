This repository contains 3 AI chatbots built with LangChain and OpenAI:

1. RAG QA Bot (rag_qa_bot.py)
- Answers questions from your documents
- Reads knowledge.txt, finds relevant parts, and answers only from that text
- Won't make up information - says "I don't know" if answer isn't in the document
- Use case: Employee policies, product docs, research papers

2. Memory Chatbot (chatbot_with_memory.py)
- Chatbot that remembers your conversation
- Each session gets a unique ID
- Remembers previous messages to give context-aware responses
- Use case: Customer support, personal assistant, tutoring

3. Topic Explainer (explainer_bot.py)
- Explains any topic in 3 sentences using fun analogies
- Witty, simple explanations that are easy to remember
- Use case: Learning, teaching, quick explanations

Each bot runs independently. Just install dependencies, add your OpenAI API key in .env, and run any file: python [filename].py