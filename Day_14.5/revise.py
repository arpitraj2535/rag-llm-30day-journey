# gonna build LCEL pipleline from day 11 here again.
from langchain_groq import ChatGroq
from dotenv import load_dotenv, find_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv(find_dotenv())  # I call my API from here
# Now I will load the pdf document and make single string
loader = PyPDFLoader('Day_11/healthcare_docs_rag.pdf')
raw_text = loader.load()

# Now i Chunk the large raw_text string. It will chunk it into smallar chunks.
# Chunking enhances LLM accuracy , saves token window. Chunk overlap prevents loss of information
chunk = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
# here the raw text is chunked and stored into 'document'
document = chunk.split_documents(raw_text)
# here I m using an embeddings model "all-MiniLM-L6-v2" for embeddings purporse
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# now we will convert the 'document' into vectors using chroma and 'embedding_model'
vector = Chroma.from_documents(
    documents=document, embedding=embedding_model, persist_directory='Day_14.5/my_local_vector')

# till now we load it-->chunk it---> embed it. Here 'it' refers to 'file' or 'document'
# Now it's time to code logic, give prompts, questions and call LCEL pipeline

print("...Bot is active! Ask your quesry!!...")
while True:
    user_query = input("YOU: ").strip()
    if user_query.lower() in ["quit", "exit"]:
        print("Thanks for Using!!")
        break

    try:
        # Here I made a retreiver which can retreive no matter the vector database(chroma,pinecode,etc)
        retreiever = vector.as_retriever()
        # Here i pulled out the relevant chunks from the user query and stored them
        matched_docs = retreiever.invoke(user_query)
        # Now I will take only the"text"part from the matched_docs and convert them into a single string.
        context_string = "\n\n".join(
            [doc.page_content for doc in matched_docs])

        # Now I will create a placeholder for "context" and "question"
        template = "Answer the user question based on following content : {context} question : {user_query}"

        # now I will create a prompt object or prompt template
        prompt = PromptTemplate(template=template, input_variables=[
                                "context", "user_query"])

        # Now i will call the LLM
        llm = ChatGroq(model='llama-3.1-8b-instant')

        # Now i will create langchain "chain"
        chain = prompt | llm | StrOutputParser()

        # NOW i WILL CREATE AI OUTPUT
        print("AI: ", end="")

        # Now i will run the "chain" using stream function
        for chunk in chain.stream({"context": context_string, "user_query": user_query}):
            print(chunk, end="", flush=True)

        # Force Newline as stream wraps up
        print()

        # Now I will add source citations to make it more transparent
        print("\nCitation/source used")
        for doc in matched_docs:
            # Here it will find name of the "source" and if no source found print "unknown source"
            source_file = doc.metadata.get("source", "Unknown File")
            # +1 is added to convert it into a human style page number
            page_number = doc.metadata.get("page", 0) + 1
            print(f"source file : {source_file} | page number : {page_number}")

    except Exception as e:
        print(f"Failed!! The error is...{e}")
