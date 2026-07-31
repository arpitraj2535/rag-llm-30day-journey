# Here I m adding multiple pdf for the first time
import os
from dotenv import load_dotenv, find_dotenv
from typing import List
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_core.documents import Document
from langchain_classic.chains.query_constructor.schema import AttributeInfo
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_community.query_constructors.chroma import ChromaTranslator

load_dotenv(find_dotenv())


def load_and_chunks_pdfs(
    pdf_dir: str,  # pdf_dir is simple a "folder" that contains all pdf.
    chunk_size: int = 500,
    chunk_overlap: int = 50
) -> List[Document]:  # This functions tell us that this returns a list of "document"
    if not os.path.exists(pdf_dir):  # It checks if pdf_dir even exists or not.
        # It will create a directory if pdf_dir does not exist.
        os.makedirs(pdf_dir)
        print(f"Created directory {pdf_dir}. Place your pdf filees here!!")
        return []  # it Returns a empty list
    print(f"Loading all files insinde {pdf_dir} using DirectoryLoader.")
    # Here, glob is a "flilter". It looks in current directory by using './' and only takes anything (denoted by *)  ending with only     .pdf .. This ensures that directory loader ignores all other type (e.g. .png , .txt , etc)
    # DirectoryLoader finds all files matching *.pdf, then uses PyPDFLoader to load each of those files into Document objects.
    loader = DirectoryLoader(pdf_dir, glob='./*.pdf', loader_cls=PyPDFLoader)
    raw_text = loader.load()  # Now I loaded all pages into document.

    if not raw_text:
        print(f"[!] No pdf found in {pdf_dir}!!")
        return []

    chunker = RecursiveCharacterTextSplitter(
        # THis has usual created the chunker for chunking process
        chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    # Now the chunking process begins for raw_text.
    documents = chunker.split_documents(raw_text)
    return documents


def initialize_vectorstore(
        documents: List[Document], embeddings: HuggingFaceEmbeddings
) -> Chroma:
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="multi_pdf_department_demo"
    )
    print("Vector database sucessfully build")
    return vectorstore


def build_self_query_retriever(
        vectorstore: Chroma,
        llm: ChatGroq
) -> SelfQueryRetriever:  # This function builds a SelfQueryRetriever.
    # It uses the LLM to understand the natural-language query and construct metadata filters, then uses the vectorstore to retrieve relevant chunks.

    metadata_field_info = [
        # So here we Gave info to llm where to look for constructing filteer using attributeinfo.
        # here "source" is the part in metadata which has stored the path of the pdf from which chunk actually came.
        # So  basically we just described our metadata which will help LLM  in filtering
        AttributeInfo(
            name="source",
            description="The full filepath or filename of the department",
            type="string"
        ),
        AttributeInfo(
            name="page",
            description="The zero-indexed page number inside the pdf document",
            type="integer"
        )

    ]
    # Here we create "document_content_description" to describe the content LLM looking for. ALso selfretreiverquery needed this to construct the prompt for metadata filtering.
    document_content_description = "Internal corporate department documents containing Engineering, Finance, Marketing, HR information"
    # Here I simply put everything together and return the selfqueryretriever
    return SelfQueryRetriever.from_llm(
        llm=llm,
        vectorstore=vectorstore,
        document_contents=document_content_description,
        metadata_field_info=metadata_field_info,
        structured_query_translator=ChromaTranslator(),
        verbose=True

    )


def execute_hard_filter_search(
        vectorstore: Chroma,
        selected_file_path: str,
        user_query: str
) -> None:
    '''This function is used for hard data meta filtering. In this the user selects the pdf that is needed to search and then ask question and Chroma looks in that specific document only'''
    formatted_path = selected_file_path
    filtered_retreiver = vectorstore.as_retriever(
        search_kwargs={"filter": {"source": formatted_path},
                       # Here WE tell the retreiver to only retrieve the chunks from the selected formatted path.
                       "k": 3}
    )
    results = filtered_retreiver.invoke(user_query)

    print(f"\n--- Hard filtered results for [{selected_file_path}]")
    if not results:
        print("No matching text chunks found in the selected document")
    for i, doc in enumerate(results, 1):
        page_num = doc.metadata.get("page", 0) + 1
        print(f"[{i}] Page : {page_num}: {doc.page_content[:200]}....\n")


def main():
    embeddings = HuggingFaceEmbeddings(
        # Selecting embeddings model with huggingface
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Temmperature is the randomness/creative AI is allowed too. with ) it will focus on fatual and be direct which is perfect for RAG
    llm = ChatGroq(model="qwen/qwen3.6-27b", temperature=0)

    # Directory path configuration where the department files is stored
    pdf_dir = "Day_16\\Testing_pdfs"

    # Now I will load and chunks the pdfs.
    documents = load_and_chunks_pdfs(pdf_dir)
    if not documents:
        print("Exiting: No document to process")
        return  # Break only works when we are inside a loop , for func we use return

    # Initialize the vector Store & SelfQueryRetriever
    vectorstore = initialize_vectorstore(documents, embeddings)
    self_query_retriever = build_self_query_retriever(vectorstore, llm)

    print(">>> Day 16 : Multi-Department RAG system active <<<")
    while True:
        print("\nSelect Operating Mode:")
        print("1.Natural Language Query/ Cross doc search ( SelfQueryRetriever)")
        print("2. Document Selectore (Hard MetaData Filtering)")
        print("Type 'exit or 'quit' to stop")

        choice = input("\nchoice (1/2): ").strip()

        if choice.lower() in ['exit', 'quit']:
            print("Day 16 completed !! Good Work")
            break

        if choice == "1":
            query = input(
                "\nEnter Query( e.g. Compare budget in finance vs marketing): ").strip()
            if not query:
                continue  # Retart loop if the query is empty
            try:
                docs = self_query_retriever.invoke(query)
                print("...Retrieved result...")

                if not docs:
                    print("No documents matched the query filtered criteria")
                for i, doc in enumerate(docs, 1):
                    # Here "os.path.basename" will return only the filename instead of whole path name.
                    source = os.path.basename(
                        doc.metadata.get("source", "unknown"))
                    page = doc.metadata.get("page", 0) + 1
                    print(f"[{i}] Document : {source} (Page: {page})")
                    print(f"Content :  {doc.page_content[:200]}...\n")

            except Exception as e:
                print(f"[!] Error during retriever : {e}")

        elif choice == "2":  # Now  we will use the hard filter method
            # Here , os.listdir went into director(here,pdf_dir) and f.endswitch ensure that file ending with .pdf is only selected (other format are ignored).
            pdf_files = [f for f in os.listdir(pdf_dir) if f.endswith(".pdf")]
            if not pdf_files:
                print("No PDF files available for Hard filtering")
                continue
            print("\n Available department Document")
            for idx, fname in enumerate(pdf_files, 1):
                print(f"{idx}, {fname}")

            try:
                file_idx = int(
                    input("\nSelect document number to lock search in: ").strip()
                )
                # Here I use file_idx -1 because the python indexing start with zero so we have to convert it before using.
                selected_file = pdf_files[file_idx-1]
                # Here it combines into a proper path , the path which is stored in metadata.
                full_path = os.path.join(pdf_dir, selected_file)

                user_q = input(
                    f"Enter question specifically for {selected_file} : ").strip()
                execute_hard_filter_search(vectorstore, full_path, user_q)

            except [ValueError, IndexError]:
                print("[!] Invalind selection choice. Please try again!!")


# This functions basically says only run the main part when we are here, if someone imports it for using it other fuction. allow other fucntionn use but don't run the main() part.
if __name__ == "__main__":
    main()
