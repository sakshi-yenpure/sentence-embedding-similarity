from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = [
    "The cat sits outside",
    "A man is playing guitar",
    "The feline is resting in the garden"
]

embeddings = model.encode(sentences)

cosine_score = util.cos_sim(embeddings[0], embeddings[2])

print(f"Similarity between Sentence 1 and Sentence 3: {cosine_score.item():.4f}")