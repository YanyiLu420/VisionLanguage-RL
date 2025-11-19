# algorithms/model.py
# -*- coding: utf-8 -*-



from typing import List, Optional, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HAS_OPENCLIP = False
_HAS_CLIP = False
try:
    import open_clip  # pip install open_clip_torch
    _HAS_OPENCLIP = True
except Exception:
    try:
        import clip  # pip install git+https://github.com/openai/clip.git
        _HAS_CLIP = True
    except Exception:
        pass



def _to_pil_image(
    img: Union[np.ndarray, "PIL.Image.Image", torch.Tensor]
) -> "PIL.Image.Image":
    from PIL import Image  # 延迟导入，避免无 PIL 时提前报错

    if isinstance(img, Image.Image):
        return img.convert("RGB")  # 统一 RGB

    # numpy: 期望 (H, W, 3)
    if isinstance(img, np.ndarray):
        arr = img
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"numpy 图像应为 (H, W, 3)，实际 {arr.shape}")
        # 允许 [0,1] 或 [0,255]；最终转 uint8
        if arr.dtype != np.uint8:
            if arr.max() <= 1.0:
                arr = np.clip(arr, 0.0, 1.0)
                arr = (arr * 255.0 + 0.5).astype(np.uint8)
            else:
                arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB").convert("RGB")

    # torch.Tensor: 支持 (C,H,W) 或 (H,W,3)
    if torch.is_tensor(img):
        t = img.detach().cpu()
        if t.ndim != 3:
            raise ValueError(f"tensor 图像应为 3 维，实际 {t.shape}")
        # (C,H,W) -> (H,W,C)
        if t.shape[0] == 3 and t.shape[-1] != 3:
            t = t.permute(1, 2, 0)
        if t.shape[-1] != 3:
            raise ValueError(f"tensor 最后一维应为 3 (RGB)，实际 {t.shape}")
        # 统一到 uint8 [0,255]
        if t.dtype.is_floating_point:
            mx = float(t.max().item()) if t.numel() > 0 else 1.0
            if mx <= 1.0:
                t = (t.clamp(0, 1) * 255.0)
            else:
                t = t.clamp(0, 255)
            t = t.to(torch.uint8)
        else:
            t = t.clamp(0, 255).to(torch.uint8)
        arr = t.numpy()
        from PIL import Image
        return Image.fromarray(arr, mode="RGB").convert("RGB")

    raise TypeError(f"不支持的图像类型: {type(img)}")



# VisionEncoder

class VisionEncoder(nn.Module):
   

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: Optional[Union[str, torch.device]] = None,
        normalize: bool = True,
        freeze: bool = True,
    ):
        super().__init__()
        self.normalize = bool(normalize)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if not (_HAS_OPENCLIP or _HAS_CLIP):
            raise ImportError(
                "未检测到 open_clip_torch 或 openai/clip。\n"
                "请先安装其一：\n"
                "  pip install open_clip_torch\n"
                "或：\n"
                "  pip install git+https://github.com/openai/clip.git"
            )

        # open_clip
        if _HAS_OPENCLIP:
            self.backend = "open_clip"

            try:
                self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
                    model_name, pretrained=pretrained
                )
            except Exception as e_first:
                if model_name.upper().startswith("RN50") and pretrained == "laion2b_s34b_b79k":
                    print("[Info] RN50 detected, switching pretrained='openai' (auto-fix, open_clip fallback)")
                    self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
                        model_name, pretrained="openai"
                    )
                else:
                    raise e_first

            self.clip_model.eval().to(self.device)
            try:
                embed_dim = int(self.clip_model.visual.output_dim)
            except Exception:
                embed_dim = 512  

        else:
            self.backend = "clip"
            model_string = model_name.replace("-", "/")
            self.clip_model, self.preprocess = clip.load(model_string, device=self.device, jit=False)
            self.clip_model.eval().to(self.device)
            try:
                embed_dim = int(self.clip_model.visual.output_dim)
            except Exception:
                embed_dim = 512

        self.embed_dim = int(embed_dim)

        if freeze:
            self.freeze_backbone()
        else:
            self.unfreeze_backbone()

    
    def freeze_backbone(self):
        for p in self.clip_model.parameters():
            p.requires_grad = False
        self.clip_model.eval()

    def unfreeze_backbone(self):
        for p in self.clip_model.parameters():
            p.requires_grad = True
        self.clip_model.train()

  
    # Core Coding Interface
    @torch.no_grad()
    def encode_images(
        self,
        images: Union[
            List[Union[np.ndarray, "PIL.Image.Image", torch.Tensor]],
            np.ndarray,
            "PIL.Image.Image",
            torch.Tensor,
        ],
        batch_size: int = 8,
    ) -> torch.Tensor:
        """
        将一组 RGB 图像编码为 [N, embed_dim] 的张量（默认 L2 归一化）。
        参数：
            images: 单张或多张图（numpy/PIL/tensor 均可；numpy 期望 HxWx3）
            batch_size: 前向批量大小
        返回：
            feats: torch.FloatTensor [N, D]（D = self.embed_dim）
        """
        if not isinstance(images, (list, tuple)):
            images = [images]
        if len(images) == 0:
            raise ValueError("encode_images 传入了空列表。")

        # 转 PIL，再走官方 preprocess
        from PIL import Image  # 局部导入，避免无依赖时提前报错
        pil_list = [_to_pil_image(img) for img in images]

        feats = []
        for i in range(0, len(pil_list), batch_size):
            chunk = pil_list[i : i + batch_size]
            # preprocess: PIL -> CHW FloatTensor
            proc_tensors = [self.preprocess(img).unsqueeze(0) for img in chunk]
            x = torch.cat(proc_tensors, dim=0).to(self.device, non_blocking=True)

            # 统一到 float32（部分实现默认 float16）
            if x.dtype != torch.float32:
                x = x.float()

            # 前向
            if self.backend == "open_clip":
                f = self.clip_model.encode_image(x)
            else:
                f = self.clip_model.encode_image(x)

            f = f.float()  # 显式转 float32
            if self.normalize:
                f = torch.nn.functional.normalize(f, dim=-1)
            feats.append(f)

        feats = torch.cat(feats, dim=0)  # [N, D]
        return feats

    # Convenience Function: Single Image Encoding
    @torch.no_grad()
    def vision_encode_one(self, image) -> torch.Tensor:
        """编码单张图像，返回 [D] 向量。"""
        feat = self.encode_images(image, batch_size=1)  # [1, D]
        return feat[0]

  
    @torch.no_grad()
    def vision_encoder(self, images, batch_size: int = 8) -> torch.Tensor:
        """
        与你日志中一致的命名：将 RGB -> CLIP embedding。
        单张/批量均可；返回 [N, D]，若是单张输入返回 [1, D]。
        """
        return self.encode_images(images, batch_size=batch_size)


    @property
    def dim(self) -> int:
        return self.embed_dim


# VisionEncoder
def build_vision_encoder(
    device: Optional[Union[str, torch.device]] = None,
    model_name: str = "ViT-B-32",
    pretrained: str = "laion2b_s34b_b79k",
    normalize: bool = True,
    freeze: bool = True,
) -> VisionEncoder:
    """
    快速构造一个 VisionEncoder。
    - device 为空自动选 cuda/cpu
    - normalize=True：输出单位化 embedding
    - freeze=True：默认冻结视觉主干，RL 更稳
    - RN50 系列若未显式指定 pretrained，会自动从 laion2b_s34b_b79k 修正为 openai
    """
    if model_name.upper().startswith("RN50") and pretrained == "laion2b_s34b_b79k":
        print("[Info] RN50 detected, switching pretrained='openai' (auto-fix)")
        pretrained = "openai"

    return VisionEncoder(
        model_name=model_name,
        pretrained=pretrained,
        device=device,
        normalize=normalize,
        freeze=freeze,
    )


# MLPActorCritic
class MLPActorCritic(nn.Module):
    """
    多模态策略-价值网络：
    假设 obs = concat([state, vision, text])，但也兼容：
      - 只有 state
      - state + vision
      - state + vision + text

    维度推断规则（可通过构造参数覆盖）：
      - 若 obs_dim <= 32 -> 全部视为 state-only
      - 若  obs_dim 在 (32, 6+512+32] -> 假定 state_dim=6，其余为 vision
      - 否则 -> 假定 state_dim=6, vision_dim=512, text_dim = obs_dim - 6 - 512
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        state_dim: Optional[int] = None,
        vision_dim: Optional[int] = None,
        text_dim: Optional[int] = None,
        hidden: int = 256,
        log_std_init: float = -0.5,
    ):
        super().__init__()

        # Automatically infer modality dimensions
        sd, vd, td = state_dim, vision_dim, text_dim
        if sd is None or vd is None or td is None or (sd + vd + td != obs_dim):
            if obs_dim <= 32:
                sd, vd, td = obs_dim, 0, 0
            elif obs_dim <= 6 + 512 + 32:
                sd, vd, td = 6, obs_dim - 6, 0
            else:
                sd = 6
                vd = 512
                td = obs_dim - sd - vd
        self.state_dim = sd
        self.vision_dim = vd
        self.text_dim = td

        # Projection layers for each modality
        self.state_proj = nn.Linear(self.state_dim, hidden)

        self.vision_proj = None
        if self.vision_dim > 0:
            self.vision_proj = nn.Linear(self.vision_dim, hidden)

        self.text_proj = None
        if self.text_dim > 0:
            self.text_proj = nn.Linear(self.text_dim, hidden)

        # Fusion layer
        multimodal_in = hidden
        if self.vision_proj is not None:
            multimodal_in += hidden
        if self.text_proj is not None:
            multimodal_in += hidden

        self.joint_fc = nn.Sequential(
            nn.Linear(multimodal_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )

        # Policy head & Value head
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Parameter(torch.ones(act_dim) * log_std_init)
        self.v = nn.Linear(hidden, 1)

        # To maintain compatibility with ac.pi_body.parameters() in train.py
        self.pi_body = nn.ModuleDict(
            {
                "state_proj": self.state_proj,
                "joint_fc": self.joint_fc,
            }
        )
        if self.vision_proj is not None:
            self.pi_body["vision_proj"] = self.vision_proj
        if self.text_proj is not None:
            self.pi_body["text_proj"] = self.text_proj


    # 多模态 forward：拆分 + 投影 + 融合
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        obs: [B, obs_dim]
        返回联合特征 h: [B, hidden]
        """
        idx = 0

        # state
        s = obs[:, idx : idx + self.state_dim]
        idx += self.state_dim
        s = F.relu(self.state_proj(s))
        parts = [s]

        # vision
        if self.vision_dim > 0 and self.vision_proj is not None:
            v = obs[:, idx : idx + self.vision_dim]
            idx += self.vision_dim
            v = F.relu(self.vision_proj(v))
            parts.append(v)

        # text
        if self.text_dim > 0 and self.text_proj is not None:
            t = obs[:, idx : idx + self.text_dim]
            idx += self.text_dim
            t = F.relu(self.text_proj(t))
            parts.append(t)

        h = torch.cat(parts, dim=-1)
        h = self.joint_fc(h)
        return h

    # 采样动作
    def act(self, obs: torch.Tensor):
        """
        obs: [B, obs_dim] 或 [obs_dim]
        返回:
          a: [B, act_dim]
          logp: [B]
          v: [B]
        """
        single = False
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
            single = True

        h = self.forward(obs)
        mu = self.mu(h)
        std = torch.exp(self.log_std).clamp(1e-4, 1.0)

        dist = torch.distributions.Normal(mu, std)
        a = dist.rsample()
        logp = dist.log_prob(a).sum(dim=-1)
        v = self.v(h).squeeze(-1)

        if single:
            a = a.squeeze(0)
            logp = logp.squeeze(0)
            v = v.squeeze(0)

        return a, logp, v

    # PPO 中用于 evaluate 的接口
    def evaluate(self, obs: torch.Tensor, act: torch.Tensor):
        """
        obs: [B, obs_dim]
        act: [B, act_dim]
        返回:
          logp_new: [B]
          entropy: [B]
          vpred: [B]
        """
        h = self.forward(obs)
        mu = self.mu(h)
        std = torch.exp(self.log_std).clamp(1e-4, 1.0)

        dist = torch.distributions.Normal(mu, std)
        logp = dist.log_prob(act).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        v = self.v(h).squeeze(-1)
        return logp, entropy, v
