from groq import Groq
import os
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())
client = Groq(api_key=os.environ["GROQ_API_KEY"])
response = client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[{"role": "user", "content": "Write a short poem about football"}]
)
print(response.choices[0].message.content)
