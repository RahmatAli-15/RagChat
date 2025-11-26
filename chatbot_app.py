import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ----------------- Step 1: Setup Groq LLM -----------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.3,
    max_tokens=700,
    api_key=GROQ_API_KEY,
)

# ----------------- Step 2: Load FAISS DB ------------------
DB_FAISS_PATH = "vectorstore/db_faiss"

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    DB_FAISS_PATH,
    embedding_model,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever(search_kwargs={"k": 3})

# ----------------- Step 3: RAG Prompt ---------------------
prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant for Miran World Company.
Use ONLY the following context to answer the question.
If the answer is not in the documents, reply: "Please ask me related about company"

<context>
{context}
</context>

Question: {question}
""")

# ----------------- Step 4: RAG Pipeline -------------------
rag_chain = (
    RunnableParallel(
        context=retriever,
        question=RunnablePassthrough()
    )
    | prompt
    | llm
    | StrOutputParser()
)

# ----------------- Step 5: Interactive Chatbot ------------
print("\n🚀 Company AI Chatbot Started")
print("Type 'exit' to quit.\n")

while True:
    query = input("You: ")
    if query.lower() == "exit":
        break

    answer = rag_chain.invoke(query)

    print("\n🤖 Bot:", answer)
    print("\n=====================================================\n")
