import os
import time
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_core.prompts import ChatPromptTemplate

# Load env
load_dotenv()

# -------------------- LLM --------------------
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.2,
    api_key=os.getenv("GROQ_API_KEY")
)

# -------------------- Embeddings --------------------
embedding = FastEmbedEmbeddings()

# -------------------- DB --------------------
DB_FAISS_PATH = "vectorstore/db_faiss"
db = FAISS.load_local(
    DB_FAISS_PATH, embeddings=embedding,
    allow_dangerous_deserialization=True
)
retriever = db.as_retriever(search_kwargs={"k": 3})


# -------------------- WhatsApp Theme --------------------
st.set_page_config(page_title="Miran Chatbot", layout="wide")

st.markdown("""
    <style>
        body {
            background-color: #ECE5DD;
        }
        .chat-header {
            background-color: #075E54;
            padding: 12px;
            color: white;
            font-size: 22px;
            text-align: center;
            border-radius: 0px 0px 8px 8px;
        }
    </style>
""", unsafe_allow_html=True)

st.markdown("<div class='chat-header'>💬 Miran World – AI Chatbot</div>", unsafe_allow_html=True)


# -------------------- Chat Bubbles --------------------
def bot_msg(msg):
    st.markdown(
        f"""
        <div style='display:flex;justify-content:flex-start;margin:8px;'>
            <div style='background:#E9EDEF;padding:10px 14px;
                        border-radius:12px;max-width:70%;
                        border:1px solid #D8D8D8;font-size:15px;'>
                <b style='color:#075E54;'>🤖 Miran Bot</b><br>{msg}
            </div>
        </div>
        """, unsafe_allow_html=True
    )


def user_msg(msg):
    st.markdown(
        f"""
        <div style='display:flex;justify-content:flex-end;margin:8px;'>
            <div style='background:#DCF8C6;padding:10px 14px;
                        border-radius:12px;max-width:70%;
                        border:1px solid #C8E6C9;font-size:15px;'>
                <b style='color:#128C7E;'>You</b><br>{msg}
            </div>
        </div>
        """, unsafe_allow_html=True
    )


# -------------------- Prompt --------------------
prompt = ChatPromptTemplate.from_template("""
You are Miran World AI assistant.

RULES:
- If question is related to company → answer SHORT with BULLET POINTS.
- If user asks OUTSIDE the company → 
    1. Tell a short funny joke.
    2. Politely ask them to ask company-related queries.
- Use ONLY the RAG context when relevant.
- Keep answers short, clear, and friendly.

Conversation:
{history}

Context:
{context}

User: {question}
""")


# -------------------- Memory --------------------
if "history" not in st.session_state:
    st.session_state.history = []
    st.session_state.started = False


# Greeting
if not st.session_state.started:
    st.session_state.history.append(
        ("bot", "Hello! 👋 I'm your Miran Assistant. Ask anything related to Miran World!")
    )
    st.session_state.started = True


# Show chat history
for role, message in st.session_state.history:
    if role == "user":
        user_msg(message)
    else:
        bot_msg(message)


# -------------------- Input Box --------------------
user_input = st.text_input(
    "Type a message...",
    key=f"input_{len(st.session_state.history)}"
)

send = st.button("Send")


# -------------------- Send Logic --------------------
if send and user_input.strip():
    # Add user message
    st.session_state.history.append(("user", user_input))

    # Retrieve docs
    docs = retriever.invoke(user_input)
    context = "\n\n".join([d.page_content for d in docs])

    # Build memory text
    history_str = "\n".join([f"{r}: {m}" for r, m in st.session_state.history])

    # Final prompt
    final_prompt = prompt.format(
        history=history_str,
        context=context,
        question=user_input
    )

    # Simulate "Typing..."
    with st.spinner("Bot is typing..."):
        time.sleep(1.2)  # Delay typing animation

    response = llm.invoke(final_prompt)
    answer = response.content

    # Add bot reply
    st.session_state.history.append(("bot", answer))

    st.rerun()
