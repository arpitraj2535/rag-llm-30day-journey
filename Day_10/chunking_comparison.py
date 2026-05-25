import os
from langchain_community.document_loaders import WikipediaLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

print("\n" + "="*40 + "\n")
print("The chuncking comparison is active")

# Now let's call an heavy wiki page
loader = PyPDFLoader('Day_10/countries_test.pdf')
raw_text = loader.load()  # It will load the raw list of docs from pdf
# Now I will merge everything inside a large text strings.
source_text = " ".join([page.page_content for page in raw_text])

print(
    f"The document loaded sucessfully !! Total raw characters : {len(source_text)}")


# micro chunks
spillter_1 = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=0)

# Standard Baseline
spillter_2 = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

# Macro chunks
spillter_3 = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)

chunks_1 = spillter_1.split_text(source_text)
chunks_2 = spillter_2.split_text(source_text)
chunks_3 = spillter_3.split_text(source_text)


# --- RUN THE EXPERIMENT ---
print("\n" + "="*40 + "\n")
print("📊 CHUNKING EXPERIMENT METRICS:")

avg_len_1 = sum(len(c) for c in chunks_1) / len(chunks_1) if chunks_1 else 0
print(
    f"Strategy 1 (200/0)   -> Chunks: {len(chunks_1)} | Avg Size: {avg_len_1:.1f} chars")

avg_len_2 = sum(len(c) for c in chunks_2) / len(chunks_2) if chunks_2 else 0
print(
    f"Strategy 2 (500/50)  -> Chunks: {len(chunks_2)} | Avg Size: {avg_len_2:.1f} chars")

avg_len_3 = sum(len(c) for c in chunks_3) / len(chunks_3) if chunks_3 else 0
print(
    f"Strategy 3 (1000/100)-> Chunks: {len(chunks_3)} | Avg Size: {avg_len_3:.1f} chars")

print("\n" + "="*40 + "\n")
print("🎯 CORE INTUITION TAKEAWAY:")
print("Small chunks (200) = High precision search, but LLM loses the big picture.")
print("Large chunks (1000) = Rich context for the LLM, but slow and wastes tokens.")
print("500 Chunks with 50 Overlap = The industry sweet spot.")
