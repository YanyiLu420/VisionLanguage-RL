

from sentence_transformers import SentenceTransformer
import torch


class TextEncoder:
    def __init__(self,
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 device: str = "cpu"):
       
        self.device = device

        print(f"[TextEncoder] Loading model: {model_name} ...")
        self.model = SentenceTransformer(model_name, device=device)

        
        self.embed_dim = self.model.get_sentence_embedding_dimension()

        print(f"[TextEncoder] Model loaded. Embedding dim = {self.embed_dim}")

    @torch.no_grad()
    def encode(self, text: str):
       
        if not isinstance(text, str):
            raise ValueError("Input must be a string.")

        emb = self.model.encode(text, convert_to_tensor=True)
        return emb.float()

    @torch.no_grad()
    def encode_batch(self, texts):
       
        emb = self.model.encode(texts, convert_to_tensor=True)
        return emb.float()



if __name__ == "__main__":
    encoder = TextEncoder(device="cpu")

    sentence = "Pick up the red block and move it to the target area."
    emb = encoder.encode(sentence)

    print("Embedding shape:", emb.shape)
    print("First 5 dims:", emb[:5])

