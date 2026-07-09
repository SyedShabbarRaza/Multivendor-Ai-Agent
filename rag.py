import os
import fitz
from dotenv import load_dotenv
load_dotenv()

# ---------------- LANGCHAIN ----------------
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

# ---------------- LANGGRAPH ----------------
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

# ---------------- PDF LOADING ----------------
# def load_pdf(file_name):
#     text_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=50,
#         chunk_overlap=10
#     )
#     doc = fitz.open(f"{file_name}.pdf")
#     text = ""
#     for page in doc:
#         text += page.get_text()
#     chunks = text_splitter.split_text(text)
#     documents = [Document(page_content=chunk) for chunk in chunks]
#     return documents


def load_all_pdfs(folder_path):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    documents = []

    for file in os.listdir(folder_path):

        if file.endswith(".pdf"):

            doc = fitz.open(os.path.join(folder_path, file))

            text = ""

            for page in doc:
                text += page.get_text()

            chunks = text_splitter.split_text(text)

            for chunk in chunks:
                documents.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "source": file
                        }
                    )
                )

    return documents

# ---------------- LLM ----------------
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("Groq_Api_Key")
)

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

if os.path.exists("FAQ_return_index"):
    print("Found existing local vector index. Loading....")
    vector_store = FAISS.load_local(
    "FAQ_return_index",
    embeddings,
    allow_dangerous_deserialization=True
)
else:
#  print("📁 Vector index not found. Building fresh index from PDFs...")
    vector_store = FAISS.from_documents(
        load_all_pdfs("./documents"),
        embeddings
    )
    vector_store.save_local("FAQ_return_index")


# ---------------- RETRIEVER ----------------
def retrieve(question):
    docs = vector_store.similarity_search(question, k=3)

    context = "\n\n".join(doc.page_content for doc in docs)

    return context


# ---------------- LANGGRAPH STATE ----------------
class State(TypedDict):
    messages: Annotated[list, add_messages]


# ---------------- NODE ----------------
def chatbot(state: State):

    # Latest user message
    question = state["messages"][-1].content

    context = retrieve(question)

    prompt = f"""
You are an AI Shopping Assistant.

Conversation History:
{state["messages"]}

Context:
{context}

Question:
{question}

Answer using BOTH the conversation history and the retrieved context.Don't make answers long by giving conversation history again and again to user.Just answer question in human way

If the answer is not present, say:
"I don't have enough information."
"""

    answer = llm.invoke(prompt)

    return {
        "messages": [answer]
    }



# ---------------- GRAPH ----------------
builder = StateGraph(State)

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

graph = builder.compile(
    checkpointer=MemorySaver()
)


def ask_question(question: str, thread_id: str):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }


    response = graph.invoke(
        {
                "messages": [
                ("user", question)
            ]
        },
        config=config
    )
    return response["messages"][-1].content



# ---------------- CHAT LOOP ----------------
# config = {
#     "configurable": {
#         "thread_id": "resume_chat"
#     }
# }

# while True:

#     question = input("\nYou: ")

#     if question.lower() == "exit":
#         break

#     response = graph.invoke(
#         {
#             "messages": [
#                 ("user", question)
#             ]
#         },
#         config=config
#     )

#     print("\nAI:", response["messages"][-1].content)