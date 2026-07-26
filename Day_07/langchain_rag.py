import os
from langchain_groq import ChatGroq
from dotenv import load_dotenv, find_dotenv
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings  # a free "vibe checker"
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import TextLoader

load_dotenv(find_dotenv())

# Now It will go the file directory and then read the file
loader = TextLoader("Day_06/knowledge.txt")
docs = loader.load()

# Now i will split it into smallar chucks so it will easy to process for AI
# it basically says that divide it into 500 character chuck and new chuck should contain lat 50 characters of previous chunk
text_splitters = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=50)
spilts = text_splitters.split_documents(docs)

# I will use hugginggacembeddings because its free , local and runs perfectly
vectorstorre = Chroma.from_documents(
    documents=spilts,
    embedding=HuggingFaceEmbeddings(),
    persist_directory="./Day_07/Langchain_local_vectordb"
)
# Now I will retrieve the top 5 most related chunk from vectorstore
retriver = vectorstorre.as_retriever(search_kwargs={"k": 5})


# Now I will call brain (API)
llm = ChatGroq(model="llama-3.1-8b-instant")

# NOw i will give it a prompt template (means prompt blueprint)
template = """Answer the question based only on the following context:
{context}

Question = {question}
"""
prompt = ChatPromptTemplate.from_template(template)

# Now i will build the chain ( a conveyor belt )
# | this means "take the question" --> "fill the prompt" --> "send to LLM" --> "Clean the output"
rag_chain = (
    {"context": retriver, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
print("Lagchain RAG is active")
query = input("YOU: ")
print(f"AI : {rag_chain.invoke(query)}")
