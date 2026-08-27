print(1)
from sentence_transformers import SentenceTransformer
print(2)
from sentence_transformers import util


original_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
print(3)
finetuned_model = SentenceTransformer(
    "models/pan_minilm_final"
)
print(4)

s1 = "The cat is sleeping on the sofa."
s2 = "A cat is resting on the couch."


original_emb1 = original_model.encode(
    s1,
    convert_to_tensor=True
)

original_emb2 = original_model.encode(
    s2,
    convert_to_tensor=True
)


fine_emb1 = finetuned_model.encode(
    s1,
    convert_to_tensor=True
)

fine_emb2 = finetuned_model.encode(
    s2,
    convert_to_tensor=True
)


print(
"Original:",
util.cos_sim(
    original_emb1,
    original_emb2
).item()
)


print(
"Fine tuned:",
util.cos_sim(
    fine_emb1,
    fine_emb2
).item()
)