from model_loader import load_model
from sentence_transformers import util

# Load model
model, device = load_model()

# Example sentences
sentence1 = "The cat is sleeping on the sofa."
sentence2 = "A cat is resting on the couch."

# Generate embeddings
embedding1 = model.encode(sentence1, convert_to_tensor=True)
embedding2 = model.encode(sentence2, convert_to_tensor=True)

print("Embedding 1 Shape:", embedding1.shape)
print("Embedding 2 Shape:", embedding2.shape)

# Cosine Similarity
similarity = util.cos_sim(embedding1, embedding2)

print(f"\nCosine Similarity: {similarity.item():.4f}")