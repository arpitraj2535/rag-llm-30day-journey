from sentence_transformers import SentenceTransformer, util

# list of 20 sentences

sentences = [
    # Tech / AI
    "Python is the most popular language for AI development.",
    "Neural networks are inspired by the human brain's structure.",
    "Retrieval Augmented Generation improves LLM accuracy.",
    "GPUs are essential for training large scale deep learning models.",
    "Cloud computing allows developers to scale applications easily.",
    "Web scraping is a technique to extract data from websites.",
    "Automation agencies use AI to streamline business workflows.",

    # Food / Cooking
    "A classic Margherita pizza uses fresh basil and mozzarella.",
    "Spices like cumin and turmeric are staples in Indian cuisine.",
    "Baking bread requires patience and the right yeast temperature.",
    "Sushi relies on high-quality raw fish and seasoned rice.",
    "Dark chocolate has a higher cocoa content than milk chocolate.",
    "Italian pasta comes in many shapes like penne and fusilli.",

    # Sports / Fitness
    "Cristiano Ronaldo is known for his incredible work ethic.",
    "The Push, Pull, Legs split is great for muscle hypertrophy.",
    "Formula 1 cars can reach speeds over 300 kilometers per hour.",
    "Cricket is a sport played with a bat and a ball in India.",
    "A marathon is a long-distance race of 42 kilometers.",
    "Olympic swimmers use specific strokes like butterfly and crawl.",
    "Weightlifting requires proper form to prevent joint injuries."
]
model = SentenceTransformer('all-MiniLM-L6-v2')

# convert texts to eombeddings and store it as tensors
corpus_embeddings = model.encode(sentences, convert_to_tensor=True)

# I will create a loop

while True:

    user_input = input(
        "\nWhat are you looking for?[type quit to exit]: ").strip()

    if user_input.lower() in ["quit", "exit"]:
        print("Thanks for using... closing system!!")
        break

    if not user_input:
        continue

    query = model.encode(user_input, convert_to_tensor=True)

    # This is semantic search. It finds the top 3 closest vectors in the corpus
    hits = util.semantic_search(query, corpus_embeddings, top_k=3)

    winners = hits[0]

    for winner in winners:  # I need to visit each winner one by one so I m using for loop for it
        # here we pull the number out of 'corpus_id' in thw winner 'dictonary'
        address = winner['corpus_id']
        # here I pull the score out of 'score' in the winner 'dictonary'
        signal_strength = winner['score']
        # here I use the address to get the original sentences
        found_text = sentences[address]

        print(f"Match: {found_text}... Strength: {signal_strength:.4f}")
