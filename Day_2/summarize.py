from dotenv import load_dotenv, find_dotenv
from groq import Groq
import os
print(">>>Script activated<<<")

load_dotenv(find_dotenv())

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


def run_summarizer():
    print("DEBUG : The engine as started")
    try:
        with open("Day_2/input.txt", "r", encoding="utf-8") as f:
            content = f.read()
    except FileNotFoundError:
        print("There is not file of this name create a new file and add some text")
        return

    # it will split the para into small "chuncks"
    raw_paragraphs = content.split("\n\n")

    # clean white spaces and removes empty lines
    paragraphs = [p.strip() for p in raw_paragraphs if p.strip()]

    # Basically it shows the process log of the process
    print(f"Found: {len(paragraphs)} chunks to process")

    summaries = []

    # we will use loop to send each "chunck" to AI factory

    for i, para in enumerate(paragraphs, 1):
        print(f"Proceesing Chunk{i}/{len(paragraphs)}...")

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": (
                "You are a strict text-processing bot. "
                "TASK: Summarize the input into EXACTLY one sentence. "
                "FORBIDDEN: Never use lists, bullet points, newlines, or colons. "
                "FORBIDDEN: Do not start with 'This text is about' or 'The summary is'. "
                "OUTPUT: Only the summary sentence itself. No other text."),
             "role": "user", "content": f"Summarize the following text into one single, concise sentence. Do NOT use lists or bullet points:\n\n{para}"}
        ]
    )
    result = response.choices[0].message.content
    summaries.append(f"Paragraph {i} Summarry : {result}")

    # we will now save the file as output
    with open("summaries.txt", "w") as f:
        f.write("\n\n".join(summaries))

    print("\n--- Factory line Finished---")
    print("Your summarises are ready in summaries.txt")


if __name__ == "__main__":
    # This two lines directesd the python when to "run" the code and when to "hold" it
    run_summarizer()
