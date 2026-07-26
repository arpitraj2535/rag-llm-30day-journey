from langchain_community.document_loaders import CSVLoader
from langchain_community.document_loaders import WikipediaLoader
from langchain_community.document_loaders import PyPDFLoader
import os
from langchain_community.document_loaders import TextLoader

print("\n" + "="*40 + "\n")
print("The universal loader is active!!")

textloader = TextLoader("Day_09/sample.txt")

textdocument = textloader.load()
print("TEXT RESULT : ", textdocument)
#


# NOW I will pull the first document from the list
print("ONLY THE CONTENT : ", textdocument[0].page_content)
# NOW I will print the metadata
print("ONLY THE METADATA : ", textdocument[0].metadata)

# PDF loader
print("\n" + "="*40 + "\n")
print("NOW the pdf file")


pdf_loader = PyPDFLoader('Day_09/test.pdf')
pdf_document = pdf_loader.load()
print(f"PDF File read sucessfully !! Total pages parsed : {len(pdf_document)}")

# NOW it's turn for a wikipedia loader


print("\n" + "="*40 + "\n")
print("Wikipedia loader is active !!")

# Here load_max_docs one tells the loader to load only most relevant search ( which is #1) so it doesn't load all the related wiki articles.
wikiloader = WikipediaLoader(
    query="indonesia", load_max_docs=1)

wiki_document = wikiloader.load()
print("THE WIKI CONTENT :\n", wiki_document[0].page_content[:200])


# Now its CSV file turn
print("\n" + "="*40 + "\n")
print("CSV reader is active")

csvloader = CSVLoader('Day_09/data.csv')
csv_docs = csvloader.load()

print(f"THE CSV CONTENT\n : {len(csv_docs)}")
print("The page content : ", csv_docs[0].page_content)
