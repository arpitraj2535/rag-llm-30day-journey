import os
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv, find_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
load_dotenv(find_dotenv())

print("bot ready, ask your query!!")

loader = PyPDFLoader('Day_10/countries_test.pdf')
raw_text = loader.load()

source_text = " ".join([page.page_content for page in raw_text])

chunk = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

docs = chunk.create_documents([source_text])

embedding_model = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')

client = Chroma.from_documents(
    documents=docs, embedding=embedding_model, persist_directory='Day_10/my_chroma_local')

LLM = ChatGroq(model='llama-3.1-8b-instant')

parsar = StrOutputParser()

ask_query = input('YOU : ').strip()

retriever = client.as_retriever()

retreived_docs = retriever.invoke(ask_query)

template = "Answer the user question based on only on the following context : {context}  question = {query}"

context_text = " ".join([docs.page_content for docs in retreived_docs])

prompt = PromptTemplate(
    template=template, input_variables=["context", "query"])

chain = prompt | LLM | parsar


print("AI : ", end="")


for chunk in chain.stream({"context": context_text, "query": ask_query}):
    print(chunk, end="", flush=True)
