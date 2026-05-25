import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv(find_dotenv())

# Now we will call the LLM model
llm = ChatGroq(model='llama-3.1-8b-instant')

# Now  i  will call parsar , it cleans the output and written it in proper string
parsar = StrOutputParser()

# Now I will assign a string that cleary declares AI his task
translation_template = "You are an expert translator who knows english and hindi. Translate the sentenced from English to Hindi. Capure emotions but only give the translated output.{text}"

# Now i give langchain an official input gate
translation_prompt = PromptTemplate.from_template(translation_template)

# Now i will create the conveyor belt
translation_chain = translation_prompt | llm | parsar

print("The translator is active!!")
english_text = input("YOU: ").strip()

print("AI : ", end="")
# Now I has to use for loop as .stream() send data in pieces so I have to catch it.
for chunk in translation_chain.stream({"text": english_text}):
    # Here --> end will tell the code stick together ( not go new line after each time loop runs, and flush will print the result immediately[piece by peice])
    print(chunk, end="", flush=True)


# Summarize text chain

print("\n" + "="*40 + "\n")
print("Summarizer is active")

summary_template = "You are expert summarizer. You will summarixe any given text into top 3 highest value bullet points.{text}"

summary_prompt = PromptTemplate.from_template(summary_template)

summary_chain = summary_prompt | llm | parsar

summary_text = input("YOU : ").strip()

print("AI ", end="")

for chunk in summary_chain.stream({"text": summary_text}):
    print(chunk, end="", flush=True)


# Q&A Which will use context to answer the query
print("/n" + "="*40 + "\n")
print("Q&A Bot is active")

qa_template = "You are an helpful assitant. Use only the provided context to answer the question. IF the question is out of the context say 'I don't know. context = {context} , \nuser question = {user_question} ,\nAnswer : "

qa_prompt = PromptTemplate.from_template(qa_template)

qa_chain = qa_prompt | llm | parsar

# simulationg what we found inside knowledge database
mock_context = "In the spring of 2018, the coastal town of Port Azure launched an experimental public transportation system called the BlueLoop Network. The project connected six districts using electric buses powered by a solar charging depot near Harbor Street. According to the municipal report published on 14 April 2018, the system reduced average commute times by 18% within the first six months. The network’s central control office was located inside the renovated East Meridian Railway Terminal, a building originally constructed in 1926. Engineers involved in the project included transport analyst Mira Solano and systems architect Daniel Keene, both of whom later spoke at the Urban Mobility Conference held in Lisbon in September 2019."

# Now I will take user questions
qa_text = input("Ask the questions : ").strip()

print("AI : ", end="")

for chunk in qa_chain.stream({"context": mock_context, "user_question": qa_text}):
    print(chunk, end="", flush=True)
