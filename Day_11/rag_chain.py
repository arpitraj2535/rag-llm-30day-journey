from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv, find_dotenv
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings


load_dotenv(find_dotenv())

loader = PyPDFLoader('Day_11/healthcare_docs_rag.pdf')
raw_text = loader.load()


chunk = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

document = chunk.split_documents(raw_text)

embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector = Chroma.from_documents(
    documents=document, embedding=embeddings_model, persist_directory='Day_11/My_local_vector')

print(">>>BOT IS ACTIVE<<< ASK YOUR QUERY!!")
while True:
    user_query = input("YOU : ").strip()
    if user_query.lower() in ["quit", "exit"]:
        print("thanks for using")
        break

    try:
        retriever = vector.as_retriever()
        matched_docs = retriever.invoke(user_query)

        context_string = "\n\n".join(
            [doc.page_content for doc in matched_docs])

        template = "Answer the user question based on following context : {context}  question : {user_query}"

        prompt = PromptTemplate(template=template, input_variables=[
                                "context", "user_query"])

        llm = ChatGroq(model='llama-3.1-8b-instant')

        chain = prompt | llm | StrOutputParser()

        print("AI : ", end="")

        for chunk in chain.stream({"context": context_string, "user_query": user_query}):
            print(chunk, end="", flush=True)

        # Force newline as the streaming wraps up
        print()

        print("\n Citations/source used : ")
        for doc in matched_docs:
            source_file = doc.metadata.get("source", "Unknown Document")
            # +1 because coverting it intoa human style page no
            page_number = doc.metadata.get("page", 0) + 1
            print(f" file : {source_file} | Page number : {page_number}")

    except Exception as e:
        print(f"Trying again.... Error is {e}")
