import os
from groq import Groq
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


def run_chatbot():
    # This list is the "RAM" of my chatbot
    messages = [{"role": "system",
                 "content": "You are an helpful AI assitant. Keep response concise"}]

    print(">>>Chatbot active - memorary : ON - type 'quit' to close<<<")

    while True:
        user_input = input("You :").strip()
        if user_input.lower() in ["quit", "exit"]:
            print("Engine shutting down...bye!")
            break
        if not user_input:
            continue

        # Add user message to history
        messages.append({"role": "user", "content": user_input})

        # Now I will call API request
        try:
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=messages
            )
            ai_respomse = response.choices[0].message.content

            # add Ai response to history so it remember it
            messages.append({"role": "user", "content": ai_respomse})

            print(f"\nAI: {ai_respomse}")

            # Now I will do memorary management (Only remember 5 to 10 recent chat)
            if len(messages) > 11:
                messages = [messages[0]] + [messages[-10]]

        except Exception as e:
            print(f"\n Trying system rest.. issue {e}")
            continue


if __name__ == "__main__":
    run_chatbot()
