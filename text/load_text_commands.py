# text/load_text_commands.py
# 轻量版文本指令集加载 + embedding
# 不依赖 sentence_transformers，只用 transformers + PyTorch

import os
from typing import List

import torch
from transformers import AutoTokenizer, AutoModel


class HFTextEncoder:
    """
    使用 HuggingFace transformers 加载一个文本编码模型，
    用 mean pooling 得到句子级 embedding。
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        print(f"[HFTextEncoder] Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        # hidden size 作为 embedding 维度
        dummy = self.tokenizer("test", return_tensors="pt")
        with torch.no_grad():
            out = self.model(**{k: v.to(self.device) for k, v in dummy.items()})
        self.embed_dim = out.last_hidden_state.size(-1)
        print(f"[HFTextEncoder] Loaded. Embedding dim = {self.embed_dim}")

    @torch.no_grad()
    def encode(self, texts: List[str]) -> torch.Tensor:
        """
        输入: list[str]
        输出: [N, D] 的 torch.FloatTensor（在 self.device 上）
        """
        if isinstance(texts, str):
            texts = [texts]

        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}

        outputs = self.model(**enc)  # last_hidden_state: [N, L, D]
        last_hidden = outputs.last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)  # [N, L, 1]

        # mean pooling（只对非 padding 位置求平均）
        summed = (last_hidden * mask).sum(dim=1)             # [N, D]
        counts = mask.sum(dim=1).clamp(min=1)                # [N, 1]
        emb = summed / counts                                # [N, D]

        return emb.float()


class CommandDataset:
    """
    读取 text_commands.txt，使用 HFTextEncoder 计算所有句子的 embedding。
    """

    def __init__(
        self,
        path: str = os.path.join(os.path.dirname(__file__), "text_commands.txt"),
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
    ):
        self.path = path
        self.device = device

        # 读取命令文本
        self.commands = self._load_file(path)
        print(f"[CommandDataset] Loaded {len(self.commands)} commands from {path}.")

        # 加载 encoder 并编码
        self.encoder = HFTextEncoder(model_name=model_name, device=device)
        with torch.no_grad():
            self.embeddings = self.encoder.encode(self.commands)  # [N, D]

        print(f"[CommandDataset] Embedding shape: {self.embeddings.shape}")

    def _load_file(self, path: str):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"text_commands file not found: {path}")
        commands = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if len(line) == 0 or line.startswith("#"):
                    continue
                commands.append(line)
        return commands

    def __len__(self):
        return len(self.commands)

    def __getitem__(self, idx):
        """
        返回 (文本, 对应的 embedding[np.ndarray])
        train.py 里会再用 torch.as_tensor 转成 tensor。
        """
        cmd = self.commands[idx]
        emb = self.embeddings[idx].detach().cpu().numpy()
        return cmd, emb


if __name__ == "__main__":
    
    dataset = CommandDataset(device="cpu")
    print("Num commands:", len(dataset))
    print("Embeddings shape:", dataset.embeddings.shape)
    print("Example:", dataset[0])
