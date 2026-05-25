

import os
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
import tempfile
from dotenv import load_dotenv, find_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
load_dotenv(find_dotenv())

st.set_page_config(page_title="DocMind Core - PDF RAG", layout="wide")
st.title("DocMind Core: Enterprise PDF Assistant")
st.caption("A production-ready RAG application for international client delivery.")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vector_store"not in st.session_state:
    st.session_state.vector_store = None

if "current_file" not in st.session_state:
    st.session_state.current_file = None

with st.sidebar:
    st.header("📥 Document Control Center")
    uploaded_file = st.file_uploader(
        "Upload client files", type="pdf", key="uploaded_file13")
    if uploaded_file and st.session_state["vector_store"] is None:
        # tempfile creation
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(uploaded_file.getbuffer())
            temp_path = temp_file.name

        loader = PyPDFLoader(temp_path)
        raw_text = loader.load()
        os.unlink(temp_path)

        try:
            text_spillter = RecursiveCharacterTextSplitter(
                chunk_size=1000, chunk_overlap=100)
            docs = text_spillter.split_documents(raw_text)

            embedding = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
            st.session_state.vector_store = Chroma.from_documents(
                embedding=embedding, documents=docs)
            st.success("Processing complete!! knowledge base ready")

            # track the file to avoid loops
            st.session_state.current_file = uploaded_file.name
            st.success("Processing complete !! Knowledge base ready")
            st.rerun()

        except Exception as e:
            st.error(f"Ingestion failed!! the error is {str(e)}")

    elif uploaded_file is None and st.session_state.vector_store is not None:
        st.session_state.chat_history = []
        st.session_state.vector_store = None
        st.session_state.current_file = None

# Now has to save existing chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("View source context"):
                for idx, src in enumerate(message["sources"]):
                    st.markdown(
                        f"source {idx + 1} (page {src["page"] + 1} \n_{src['text']}_"
                    )


# Ask user query
if user_qeury := st.chat_input("Ask the question from documents"):
    with st.chat_message("user"):
        st.write(user_qeury)
    st.session_state.chat_history.append(
        {"role": "user", "content": user_qeury})

    # Generate response via RAG
    if st.session_state.vector_store is not None:
        with st.chat_message("assitant"):
            with st.spinner("analysing documents"):
                # setup retriever and LLM Engire
                base_retriever = st.session_state.vector_store.as_retriever(search_kwargs={
                                                                            "k": 5})
                # temperature here means imagination/creatiity - the higher the temperature the highes the creative. Lower temperature are good for RAG as we wany grounded answers
                llm = ChatGroq(model='llama-3.1-8b-instant', temperature=0.2)
                # instructing The LLM as as a translator or rephraser instead of giving answer
                contextualize_q_system_prompt = (
                    "Given a chat history and the latest user question "
                    "which might reference context in the chat history, "
                    "formulate a standalone question which can be understood "
                    "without the chat history. Do NOT answer the question, "
                    "just rephrase it if needed and otherwise return it as is."
                )
                # Now we will create a empty slot in the prompt template where the previous conversation message will automatically fill during runtime.
                contextualize_q_prompt = ChatPromptTemplate.from_messages(
                    ["system", contextualize_q_system_prompt, MessagesPlaceholder("chat_history"), "human", "{input}"])
                # building a dedicated retriever who will intercept the raw query and rephrase it via LLM first
                history_aware_retriever = create_history_aware_retriever(
                    llm,  base_retriever, contextualize_q_prompt)

                # New groudned prompt with Q&A chains
                qa_system_prompt = (
                    "You are an elite research analyst. Answer the question using ONLY the provided text context. ""If you cannot find the answer, state explicitly that it cannot be verified from the document.\n\nContext:\n{context}")
                # Additng a history setup in the final prompt layer which will be send to llm
                qa_prompt = ChatPromptTemplate.from_messages(
                    [("system", qa_system_prompt), MessagesPlaceholder("chat_history"), ("human", "{input}")])

                # instead of manuammy connecting every component using LCEL . We are now using langchainnative buidler which handles this automatically
                question_answer_chain = create_stuff_documents_chain(
                    llm, qa_prompt)
                rag_chain = create_retrieval_chain(
                    history_aware_retriever, question_answer_chain)

                # Sliding window memorary to process only last four messages
                recent_chat_history = st.session_state.chat_history[-4:]

                # Tranfrom UI conversation state into AI conversation context
                native_history = []
                for msg in recent_chat_history:
                    if msg["role"] == "user":
                        native_history.append(
                            HumanMessage(content=msg['content']))
                    if msg["role"] == "assistant":
                        native_history.append(
                            AIMessage(content=msg['content']))

                # I m now invoking a structural retrival chain instead of a single shot query
                response = rag_chain.invoke(
                    {"input": user_qeury, "chat_history": native_history})
                response_text = response["answer"]

                # extract metadata ddynamically from direct the langchain bundle
                sources = []
                if "context" in response:
                    sources = [
                        {"page": doc.metadata.get('page', 0), "text": doc.page_content[:150]} for doc in response["context"]
                    ]

                # render response
                st.write(response_text)

                # Render sources dynamically using expanders
                with st.expander("📚 View Sourced Context"):
                    for idx, src in enumerate(sources):
                        st.markdown(
                            f"Sources {idx + 1} (Page {src['page'] + 1}: *\n_{src['text']}..._"
                        )

                    # update chat session jhostroy with sources and chats
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response_text,
                        "sources": sources
                    })

    else:
        with st.chat_message("assistant"):
            st.warning(
                "Please upload the PDF in the sidebar to initiliaze the retrieval process")
