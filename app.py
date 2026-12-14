from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain.chat_models import init_chat_model
import streamlit as st
from reranker import re_ranker_docs

def process_pdf(path):
    loader = PyMuPDFLoader(file_path=path)
    docs=loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=300,chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2" 
    )

    vector_store = InMemoryVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vector_store







llm= init_chat_model("groq:openai/gpt-oss-20b")


def ask(query,vector_store):
    documents = vector_store.similarity_search(query,k=10)
    documents=re_ranker_docs(documents, query)
    context = ""
    for doc in documents:
        context+=doc.page_content + "\n\n"

    prompt = f"""You always generate answer for user's query based on provided context
    query :{query}
    context:{context}
    """

    res= llm.invoke(prompt)
    return res.content



##ui design

st.subheader("📃Document QnA Bot")


if "is_uploaded" not in st.session_state:
    st.session_state.is_uploaded =False

if "vector_store" not in st.session_state:
    st.session_state.vector_store =None

if "messages" not in st.session_state:
    st.session_state.messages =[]

if not st.session_state.is_uploaded:
    file = st.file_uploader("Uploader your Document",type="pdf")

    if file:
        with open(f"uploads/{file.name}","wb") as f:
            f.write(file.getvalue())


        filePath = f"uploads/{file.name}"
        vector_store = process_pdf(filePath)

        st.session_state.vector_store = vector_store
        st.session_state.is_uploaded =True
        st.rerun()

if st.session_state.is_uploaded and st.session_state.vector_store:
    for msg in st.session_state.messages:
        st.chat_message(msg['role']).markdown(msg['content'])

    query = st.chat_input("Ask anything from your Doument📃")
    if query:
        st.chat_message("user").markdown(query)
        st.session_state.messages.append({"role":"user","content":query})
        ans = ask(query, st.session_state.vector_store)
        st.chat_message("ai").markdown(ans)
        st.session_state.messages.append({"role":"ai","content":ans})

