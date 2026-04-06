import os
import json
import operator
import re
import markdown

from typing import TypedDict, Annotated, List
from dotenv import load_dotenv
from pathlib import Path

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.messages import AnyMessage, SystemMessage, HumanMessage
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredMarkdownLoader

from langgraph.graph import add_messages, StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()

load_dotenv()

vectorstore = Chroma(
    embedding_function=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"),
    collection_name="recipes"
)

class MessageState(TypedDict):
    messages : Annotated[list[AnyMessage], add_messages]
    docs : List[Document]
    chunks : List[Document]
    # llm_calls : int
    folder : str

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)

# def llm_calls(state: dict) -> dict:
#     return {
#         "messages": [
#             model.invoke(
#                 [
#                     SystemMessage(
#                         content="""
#                         You are an AI assistant which is expert in code related tasks.
#                         """
#                     )   
#                 ]
#                 + state["messages"]
#             )
#         ],
#         "llm_calls" : state.get("llm_calls", 0) + 1
#     }


#__________________Nodes_____________
def load_files(state: MessageState):
    docs = []
    for path in Path(state["folder"]).iterdir():
        ext = path.suffix.lower()

        if ext == ".pdf":
            docs.extend(PyPDFLoader(str(path)).load())
        elif ext == ".txt":
            docs.extend(TextLoader(str(path)).load())
        elif ext in (".mdx", ".md", ".markdown"):
            docs.extend(UnstructuredMarkdownLoader(str(path)).load())

    return {"docs": docs}


#_______________Clean and split_________
def clean_and_split(state: MessageState):
    cleaned = []
    for doc in state["docs"]:
        text = re.sub(r"\n{3,}", "\n\n", doc.page_content).strip()
        if text:
            doc.page_content = text
            cleaned.append(doc)

    chunks = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20).split_documents(cleaned)
    return {"chunks": chunks}

#__________________Embedding________
def embedded_and_store(state: MessageState):
    vectorstore.add_documents(state["chunks"])
    print(f"Indexed {len(state['chunks'])} chunks")
    return {}

#________________Graph_______

workflow = StateGraph(MessageState)

# workflow.add_node("llm", llm_calls)
workflow.add_node("load_files", load_files)
workflow.add_node("clean_and_split", clean_and_split)
workflow.add_node("embed_and_store", embedded_and_store)

workflow.add_edge(START, "load_files")
workflow.add_edge("load_files", "clean_and_split")
workflow.add_edge("clean_and_split", "embed_and_store")
workflow.add_edge("embed_and_store", END)

graph = workflow.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "thread_1"}}


result = graph.invoke({
        "folder": "./mutilple-types-files/Tutorial-30"
    }, config)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 10, "fetch_k": 50}
)

rag = (
    {"context": retriever | (lambda docs: "\n\n".join(d.page_content for d in docs)),
    "question": RunnablePassthrough()} 
    | ChatPromptTemplate.from_template("Answer based on context:\n{context}\n\nQ: {question}")
    | model
    | StrOutputParser()
)


while True:
    user_input = input("YOU :")

    if user_input.strip() in ["quit", "exit", "Bye"]:
        print("Bye Bye!!!")
        break
    
    print("AI : ", rag.invoke(user_input))