# Here i m going to test the "mmr" and " naive" similarity vector based searches.

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings

loader = PyPDFLoader('Day_15/the_test.pdf')
raw_text = loader.load()  # Now the document is loaded in 'raw_text'

# We created the chunker but havenn't the 'raw_text' yet
chunk = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
# Now we will chunk the 'raw_text'. ALso remember "documents" also consists of meta along with text.
documents = chunk.split_documents(raw_text)
# Now we will find the embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2")
# Now we will use the model to create the embeddings
vector = Chroma.from_documents(
    documents=documents, embedding=embedding_model, persist_directory='Day_15/my_local_vector')
# Now we wil read user query
print(">>> The bot is active.<<<")
while True:
    user_query = input("YOU: ").strip()
    if user_query.lower() in ["quit", "exit"]:
        print("Bot shuting down.\nthanks for using!!")
        break
    if not user_query:
        continue

    # Now we are comparing "Naive" and "mmr" similarity searches
    try:
        # METHOD A : "NAIVE SIMILARITY SEARCHES"
        # Now I created a retriever interface.
        print("Standard Similar searches... top 3 results")
        similarity_searches = vector.as_retriever(
            search_type='similarity',
            search_kwargs={"k": 3}
        )
        # Now I will retrieve the chunks relavant to user_query
        similarity_docs = similarity_searches.invoke(user_query)
        # Fianlly now we print it
        # Here enum
        for i, docs in enumerate(similarity_docs, 1):
            print(f"[{i}] {docs.page_content[:150]}...\n")

        # METHOD B : MMR(MAXIMUM MARGINAL RELEVANCE) SEARCH
        print("---MMR Diversity searches... ( top 3 matches)")
        mmr_searches = vector.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 3,   # Here we selected the highest relevance considing diversify using MMR
                "fetch_k": 6,  # selected more initally chunks to have a larger pool to choose from
                "lambda.mult": 0.5}  # This is used to decide the level of diversifying and relevance. it ranges from '0.0' to '1.0'. The lower the number the higher the diversifying and lesser the relevancy. so 0.5 is perfect balance of diversify and relvancy.
        )
        # now we will use the retriever( mmr version here)
        mmr_docs = mmr_searches.invoke(user_query)

        # finally we will print mmr version too
        for i, docs in enumerate(mmr_docs, 1):
            print(f"[{i}] {docs.page_content[:150]}....\n")

        # METHOD C: SIMIALARITY THRESHOLD SCORE
        print("---Threshold score search...")
        threshold_searches = vector.as_retriever(
            search_type='similarity_score_threshold',
            search_kwargs={
                "k": 3,
                "score_threshold": 0.7}
        )
        # Now we will retrieve
        threshold_docs = threshold_searches.invoke(user_query)

        # Now we will print this too
        for i, docs in enumerate(threshold_docs, 1):
            print(f"[{i}] {docs.page_content[:150]}.....\n")

    except Exception as e:
        print(f"Error...!! The error is {e}")
