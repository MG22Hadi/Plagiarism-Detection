from sentence_transformers import SentenceTransformer
import torch


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_model():
    """
    Load the Sentence Transformer model and move it to the available device.

    Returns:
        model (SentenceTransformer): Loaded model.
        device (torch.device): CPU or CUDA device.
    """

    # Select the available device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load the pre-trained Sentence Transformer
    model = SentenceTransformer(
    MODEL_NAME,
    device=device
    )

    print(f"Model loaded successfully.")
    print(f"Using device: {device}")

    return model, device