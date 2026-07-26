import os
from groq import Groq
from dotenv import load_dotenv, find_dotenv
import chromadb

load_dotenv(find_dotenv())

with open('Day_06/knowledge.txt', 'r') as f:
    raw_text = f.read()

text = raw_text.split('\n\n')

# Now i will set a persistence space in my laptop
client = chromadb.PersistentClient('./Day_06/Vectordb_local')

# Now i will create a new collection
para = client.get_or_create_collection(name="MINI_running_RAG")

# Now i will create unique ids for para
ids = [f"id...{i}" for i in range(len(text))]

if para.count() == 0:
    para.add(documents=text, ids=ids)

# Now i will use my API key through env file
groq_api = Groq(api_key=os.environ.get("GROQ_API_KEY"))


print("BOT active please ask your query")

while True:
    messages = [{"role": "system",
                 "content": "Here is some information from my database. Use ONLY this information to answer the user's question"}]
    # I will ask the user for the question
    user_input = input("YOU : ").strip()
    if user_input.lower() in ["quit", "exit"]:
        break

    if not user_input:
        continue

    try:
        n_results = 8
        query_text = para.query(query_texts=[user_input], n_results=n_results)

        context = query_text['documents'][0]
        Joined_context = "\n".join(context)

        # I will create a new variable to merge the asnwers
        final_response = f"Here is the information : {Joined_context}. Now answer this : {user_input}"

        messages.append({"role": "user", "content": final_response})

        response = groq_api.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=messages
        )

        ai_response = response.choices[0].message.content
        print(f"AI : {ai_response}")

    except Exception as e:
        print(f"Trying to reset.... error is {e}")
