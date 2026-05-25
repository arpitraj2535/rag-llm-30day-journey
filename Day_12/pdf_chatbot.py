import os
import tempfile
import streamlit as st
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

# configure page layout
st.set_page_config(page_title="DocMind Core - PDF RAG", layout="wide")
st.title('📄 DocMind Core: Enterprise PDF Assistant')
st.caption("A production-ready RAG application for international client delivery.")

# Now i will make a memorary safeguard. it will a short term memorary.
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "current_file" not in st.session_state:
    st.session_state.current_file = None


# sidebar desining and logistical layer
with st.sidebar:
    st.header("📥 Document Control Center")
    uploaded_file = st.file_uploader("Upload Client File", type="pdf")

    if uploaded_file and st.session_state["vector_store"] is None:
        # Now I will open a secure but temeporary file on my machine
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
            temp_file.write(uploaded_file.getbuffer())
            temp_path = temp_file.name

        try:

            # hand the physical temp path to the loader
            loader = PyPDFLoader(temp_path)
            raw_text = loader.load()

            # Now I will delete the file from the drive after the extraction of it.
            os.unlink(temp_path)

            text_spilliter = RecursiveCharacterTextSplitter(
                chunk_size=500, chunk_overlap=50)
            docs = text_spilliter.split_documents(raw_text)

            embeddings = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
            st.session_state.vector_store = Chroma.from_documents(
                embedding=embeddings, documents=docs)
            st.success("✨ Processing Complete! Knowledge Base Ready.")

            # track current file name to avoid processing loops on text submissiom
            st.session_state.current_file = uploaded_file.name
            st.success("Processing Complete !! Knowledge base ready!!")
            st.rerun()  # Refresh layout to validate state lock

        except Exception as e:
            st.error(f"Ingestion failure : {str(e)}")

    elif uploaded_file is None and st.session_state.vector_store is not None:

        # Reset to default --> old chat memorary as well old chat with citations will be cleared
        st.session_state.vector_store = None
        st.session_state.chat_history = []
        st.session_state.current_file = None

# Display existing conversation history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("📚 View Sourced Context"):
                for idx, src in enumerate(message["sources"]):
                    st.markdown(
                        f"**source {idx+1} (Page {src['page']+1}):**\n_{src['text']}_")


# Accept user query
if user_query := st.chat_input("Ask the question from the document : "):
    # Disple user query isntantly
    with st.chat_message("User"):
        st.write(user_query)
    st.session_state.chat_history.append(
        {"role": "user", "content": user_query})

    # Generate response via RAG
    if st.session_state.vector_store is not None:
        with st.chat_message("assistant"):
            with st.spinner("Analysing documentations..."):
                # top 3 relevant search
                retreiver = st.session_state.vector_store.as_retriever(search_kwargs={
                    "k": 3})
                retrieved_docs = retreiver.invoke(user_query)

                # Now we wil construct grounding and exxternal data struture
                context_str = "\n\n".join(
                    [doc.page_content for doc in retrieved_docs])
                sources = [{"page": doc.metadata.get(
                    "page", 0), "text": doc.page_content[:150]} for doc in retrieved_docs]

                # construct a system istrutiom grounding prompt
                prompt = ChatPromptTemplate.from_messages(
                    [("system", "You are an elite research analyst. Answer the question using ONLY the provided text context. If you cannot find the answer, state explicitly that it cannot be verified from the document.\n\nContext:\n{context}"), ("human", "{question}")])

                # Now I will use groq model
                llm = ChatGroq(model='llama-3.1-8b-instant')

                # LCEL impletations
                chain = prompt | llm | StrOutputParser()
                respomse_text = chain.invoke(
                    {"context": context_str, "question": user_query})

                # render response
                st.write(respomse_text)

                # Render sources dynamicallly using expanders
                with st.expander("📚 View Sourced Context"):
                    for idx, src in enumerate(sources):
                        st.markdown(
                            f"**Source{idx+1} (Page {src['page'] + 1}): **\n_{src['text']}..._")

                # Update session history with answers and sources
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": respomse_text,
                    "sources": sources})

    else:
        with st.chat_message("assitant"):
            st.warning(
                "Please upload the PDF in the sidebar to initiliaze the retrieval process")
