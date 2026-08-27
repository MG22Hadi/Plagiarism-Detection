import torch
import transformers
import sentence_transformers
import datasets
import sklearn
import pandas
import numpy

# print("All libraries installed successfully!")

# print("Torch:", torch.__version__)
# print("Transformers:", transformers.__version__)
# print("Sentence Transformers:", sentence_transformers.__version__)
# print("Datasets:", datasets.__version__)


import torch

print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Running on CPU")