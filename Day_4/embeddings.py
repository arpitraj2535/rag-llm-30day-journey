from sentence_transformers import SentenceTransformer, util

sentences = [
    "The sun is shining today", "It is a beautiful sunny day", "Python is great language for AI",
    "I love coding in Python", "The refrigerator is empty"
]
model = SentenceTransformer('all-MiniLM-L6-v2')

# convert text to maths (embeddings)
embeddings = model.encode(sentences)

query_sentence = ["I enjoy programming with Python"]
embeddings2 = model.encode(query_sentence)

# Now I will add for loop logic to compare them
for i in range(len(sentences)):
    score = util.cos_sim(embeddings2[0], embeddings[i])
    print(
        f"The score between {query_sentence[0]} and {sentences[i]} is : {score.item():.4f}")
