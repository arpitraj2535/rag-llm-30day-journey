import chromadb
documents = [
    "The abacus was one of the earliest counting machines, used for basic arithmetic.",
    "Charles Babbage designed the Difference Engine, a precursor to the modern computer.",
    "Ada Lovelace is credited as the first computer programmer for her work on Babbage's designs.",
    "The Turing Machine, a theoretical model, defines the limits of what can be computed.",
    "ENIAC was the first general-purpose electronic digital computer, completed in 1945.",
    "The invention of the transistor at Bell Labs revolutionized electronics and computing.",
    "Integrated circuits allowed thousands of transistors to be placed on a single silicon chip.",
    "The microprocessor, or a CPU on a chip, made personal computing possible in the 1970s.",
    "Graphical User Interfaces (GUI) replaced text-based commands, making computers accessible.",
    "The World Wide Web was invented by Tim Berners-Lee to share information globally.",
    "Artificial Intelligence as a field began at the Dartmouth Workshop in 1956.",
    "Symbolic AI focused on high-level logic and rules to mimic human reasoning.",
    "The AI Winter refers to periods of reduced funding and interest in AI research.",
    "Expert systems were a major AI success in the 1980s, used in specialized industries.",
    "Neural networks are inspired by the biological structure of the human brain.",
    "Backpropagation is an algorithm used to train neural networks by minimizing errors.",
    "Deep Learning uses many layers of neural networks to solve complex patterns.",
    "GPUs are essential for modern AI because they handle massive parallel calculations.",
    "Natural Language Processing allows machines to read and understand human text.",
    "Computer Vision enables AI to identify and process objects in images and videos.",
    "Robotics combines AI with mechanical engineering to perform physical tasks.",
    "The Turing Test evaluates if a machine can exhibit intelligent behavior like a human.",
    "Large Language Models are trained on massive datasets to generate human-like text.",
    "Reinforcement Learning involves an agent learning through rewards and punishments.",
    "Edge computing processes data closer to the source, reducing latency for AI tasks.",
    "Quantum computing uses qubits to perform calculations much faster than classical bits.",
    "AI ethics focuses on fairness, accountability, and transparency in algorithms.",
    "Cloud computing provides the massive storage and power needed for modern AI scale.",
    "Artificial General Intelligence (AGI) is the hypothetical ability of AI to learn any task.",
    "Human-AI collaboration aims to enhance human productivity rather than replace it."
]
# 1 I will create persistence space and save a permanent folder in my "hard drive" of laptop
client = chromadb.PersistentClient(path='./Day_05/my_local_vectordb')

# Create a collection(it is a specific cabinant of the file)
collection = client.get_or_create_collection(name='Tech_AI')

# Now I will IDs for each item. IDs are unique to each item and is used by chromadb to find relevant answers
ids = [f"id_{i}"for i in range(len(documents))]

# Now I will move text from my script into the hard drive
# collection.add(documents=documents, ids=ids)

# I will now define 3 questions as list
question = [
    'What is the history of computing', 'how to get?', 'What does Human-AI collaboration aims?']
n_results = 3
query_text = collection.query(query_texts=question, n_results=n_results)

# Now I will create a nested loop because One loop here would not be enough
for i in range(len(question)):
    print(f"\n---Result for question : {question[i]}---")
    for j in range(n_results):
        # accering the speicifc test and score using coordinated[i][j]
        content = query_text['documents'][i][j]
        score = query_text['distances'][i][j]
        print(f"Match = {j+1} (Score : {score:.4f}): {content}")
