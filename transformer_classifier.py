# -*- coding: utf-8 -*-
"""A small, readable Transformer encoder for sentiment classification.

The implementation intentionally exposes the important building blocks instead
of wrapping ``nn.TransformerEncoder``:

* pre-normalization with RMSNorm;
* multi-head self-attention backed by PyTorch SDPA;
* a parameter-matched SwiGLU feed-forward network;
* a learned CLS token plus padding-aware mean pooling;
* raw classification logits for ``CrossEntropyLoss``.

The model is educational, but every operation is also suitable for real text
classification once a tokenizer and a labelled dataset are connected.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
@dataclass
class Config:
    """All model and training hyperparameters in one place.

    ``d_ff=1408`` is deliberate. A plain FFN has two large matrices, whereas
    SwiGLU has three. For ``d_model=512``, 1408 is the nearest multiple of 64
    to ``8 / 3 * d_model`` and keeps the parameter budget close to a classic
    2048-wide ReLU/GELU FFN.
    """

    vocab_size: int = 10_000
    pad_token_id: int = 0
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 1_408
    n_layers: int = 6
    max_seq_len: int = 128
    dropout: float = 0.1
    norm_eps: float = 1e-6
    num_classes: int = 2
    label_smoothing: float = 0.05
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    epochs: int = 10

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model 必须能被 n_heads 整除")
        if self.d_model % 2 != 0:
            raise ValueError("正弦位置编码要求 d_model 为偶数")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout 必须位于 [0, 1) 区间")
        if not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("pad_token_id 必须位于词表范围内")


config = Config()


def default_device() -> torch.device:
    """Select CUDA, Apple MPS, or CPU without hard-coding one device."""

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# 2. Sinusoidal positional encoding
# ---------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    """Add fixed sine/cosine position vectors to token embeddings."""

    def __init__(self, d_model: int, max_len: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        frequency = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10_000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * frequency)
        pe[:, 1::2] = torch.cos(position * frequency)

        # (L, D) -> (1, L, D). The leading singleton dimension lets PyTorch
        # broadcast one position table across every sample in the batch.
        self.register_buffer("pe", pe.unsqueeze(0), persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.pe.size(1):
            raise ValueError(
                f"序列长度 {x.size(1)} 超过位置编码上限 {self.pe.size(1)}"
            )
        x = x + self.pe[:, : x.size(1)].to(dtype=x.dtype)
        return self.dropout(x)


# ---------------------------------------------------------------------------
# 3. RMSNorm: the normalization used by many modern language models
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    r"""Normalize vector magnitude without subtracting the mean.

    .. math::

        \operatorname{RMSNorm}(x)
        = \gamma \odot \frac{x}{\sqrt{\operatorname{mean}(x^2)+\epsilon}}

    The statistic is computed in float32 for numerical stability during mixed
    precision training. Unlike LayerNorm, RMSNorm has no learned bias and does
    not force the feature mean to zero.
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_float = x.float()
        rms_inverse = torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normalized = (x_float * rms_inverse).to(dtype=input_dtype)
        return (self.weight.to(dtype=input_dtype) * normalized).to(dtype=input_dtype)


# ---------------------------------------------------------------------------
# 4. Multi-head self-attention
# ---------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    """Self-attention using PyTorch scaled-dot-product attention (SDPA).

    SDPA may dispatch to a fused Flash Attention or memory-efficient kernel on
    supported hardware. ``mask=True`` means that a key token is valid.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model 必须能被 n_heads 整除")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attention_dropout = dropout

        # A single projection is faster than three separate Linear calls. Its
        # output is split into Q, K, and V immediately afterwards.
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        qkv = self.qkv_proj(x)
        qkv = qkv.view(batch_size, seq_len, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, L, D_h)
        query, key, value = qkv.unbind(dim=0)

        attention_mask = None
        if mask is not None:
            if mask.shape != (batch_size, seq_len):
                raise ValueError(
                    f"mask 应为 {(batch_size, seq_len)}，实际为 {tuple(mask.shape)}"
                )
            # (B, L) -> (B, 1, 1, L), broadcast over heads and query positions.
            # For SDPA boolean masks, True means "this key may be attended to".
            attention_mask = mask[:, None, None, :].to(dtype=torch.bool)

        context = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=False,
        )

        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, seq_len, self.d_model)
        return self.out_proj(context)


# ---------------------------------------------------------------------------
# 5. SwiGLU feed-forward network
# ---------------------------------------------------------------------------
class SwiGLUFeedForward(nn.Module):
    r"""A gated FFN used by many recent language models.

    .. math::

        \operatorname{SwiGLU}(x)
        = W_{down}\left[\operatorname{SiLU}(W_{gate}x)
          \odot (W_{up}x)\right]

    ``up_proj`` supplies candidate content. ``gate_proj`` decides, from the
    same token representation, how much of each candidate feature should pass.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated_features = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(self.dropout(gated_features))


# ---------------------------------------------------------------------------
# 6. Transformer block: Pre-RMSNorm + residual connections
# ---------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    r"""A pre-normalized encoder block.

    .. math::

        h &= x + \operatorname{Dropout}(\operatorname{Attention}
             (\operatorname{RMSNorm}(x))) \\
        y &= h + \operatorname{Dropout}(\operatorname{SwiGLU}
             (\operatorname{RMSNorm}(h)))

    Because normalization is inside each residual branch, the identity path is
    explicit. This improves optimization at depth, but it does not make the
    complete Jacobian literally equal to one or guarantee "lossless" gradients.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        norm_eps: float,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model, norm_eps)
        self.ffn_norm = RMSNorm(d_model, norm_eps)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = SwiGLUFeedForward(d_model, d_ff, dropout)
        self.residual_dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x + self.residual_dropout(self.attn(self.attn_norm(x), mask))
        x = x + self.residual_dropout(self.ffn(self.ffn_norm(x)))
        return x


# ---------------------------------------------------------------------------
# 7. Complete sentiment classifier
# ---------------------------------------------------------------------------
class SentimentTransformer(nn.Module):
    """Transformer encoder with learned CLS and masked-mean pooling."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.config = cfg

        self.embedding = nn.Embedding(
            cfg.vocab_size,
            cfg.d_model,
            padding_idx=cfg.pad_token_id,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))

        # One extra position is reserved for the learned CLS token.
        self.pos_encoding = PositionalEncoding(
            cfg.d_model,
            max_len=cfg.max_seq_len + 1,
            dropout=cfg.dropout,
        )
        self.encoder_layers = nn.ModuleList(
            [
                TransformerBlock(
                    cfg.d_model,
                    cfg.n_heads,
                    cfg.d_ff,
                    cfg.dropout,
                    cfg.norm_eps,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)

        # CLS summarizes global interaction; masked mean preserves evidence
        # distributed across all real tokens. Their concatenation is useful for
        # sentiment cues that may be local ("excellent") or compositional
        # ("not ... good").
        self.classifier = nn.Sequential(
            nn.Linear(2 * cfg.d_model, cfg.d_model),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.num_classes),
        )

        self.apply(self._init_weights)
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)

        # Keep the padding embedding exactly zero after the generic initializer.
        with torch.no_grad():
            self.embedding.weight[cfg.pad_token_id].zero_()

        # Residual output projections use a depth-aware smaller initialization.
        # This limits the variance accumulated by 2 * n_layers residual branches.
        residual_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        for block in self.encoder_layers:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids 必须具有形状 (batch, sequence_length)")
        if input_ids.size(1) > self.config.max_seq_len:
            raise ValueError(
                f"输入长度 {input_ids.size(1)} 超过 max_seq_len="
                f"{self.config.max_seq_len}"
            )

        if mask is None:
            mask = input_ids.ne(self.config.pad_token_id)
        else:
            if mask.shape != input_ids.shape:
                raise ValueError("mask 必须与 input_ids 形状相同")
            mask = mask.to(device=input_ids.device, dtype=torch.bool)

        batch_size = input_ids.size(0)
        token_embeddings = self.embedding(input_ids) * math.sqrt(self.config.d_model)
        cls = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls, token_embeddings], dim=1)

        cls_mask = torch.ones(batch_size, 1, dtype=torch.bool, device=input_ids.device)
        full_mask = torch.cat([cls_mask, mask], dim=1)
        x = self.pos_encoding(x)

        for layer in self.encoder_layers:
            x = layer(x, full_mask)

        x = self.final_norm(x)
        cls_representation = x[:, 0]
        token_states = x[:, 1:]

        token_mask = mask.unsqueeze(-1).to(dtype=token_states.dtype)
        token_sum = (token_states * token_mask).sum(dim=1)
        token_count = token_mask.sum(dim=1).clamp_min(1.0)
        mean_representation = token_sum / token_count

        pooled = torch.cat([cls_representation, mean_representation], dim=-1)
        # Return raw logits. CrossEntropyLoss applies log-softmax internally.
        return self.classifier(pooled)


# Backward-compatible name retained for notebooks that used the old class.
MaxPowerTransformerForClassification = SentimentTransformer


# ---------------------------------------------------------------------------
# 8. Loss, optimizer, and scheduler
# ---------------------------------------------------------------------------
def get_loss_fn(label_smoothing: float = 0.05) -> nn.Module:
    """Cross entropy for mutually exclusive sentiment labels."""

    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


def build_optimizer(model: nn.Module, cfg: Config) -> AdamW:
    """Apply weight decay to matrix weights, but not bias or norm parameters."""

    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim < 2 or name.endswith("bias") or "norm" in name:
            no_decay.append(parameter)
        else:
            decay.append(parameter)

    return AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
    )


def get_scheduler(
    optimizer: AdamW,
    warmup_steps: int,
    total_steps: int,
) -> LambdaLR:
    """Linear warmup followed by a single half-cosine decay."""

    if total_steps <= 0:
        raise ValueError("total_steps 必须为正数")
    warmup_steps = min(max(0, warmup_steps), total_steps)

    def lr_multiplier(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_multiplier)


# ---------------------------------------------------------------------------
# 9. Training loop
# ---------------------------------------------------------------------------
def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: AdamW,
    scheduler: LambdaLR,
    loss_fn: nn.Module,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    epoch: int,
) -> float:
    model.train()
    total_loss = 0.0
    amp_enabled = device.type == "cuda"

    for batch_idx, (input_ids, labels) in enumerate(dataloader):
        input_ids = input_ids.to(device, non_blocking=amp_enabled)
        labels = labels.to(device, non_blocking=amp_enabled)
        mask = input_ids.ne(model.config.pad_token_id)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            logits = model(input_ids, mask)
            loss = loss_fn(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.detach().item()
        if batch_idx % 50 == 0:
            print(
                f"Epoch {epoch} | Batch {batch_idx} | "
                f"Loss {loss.detach().item():.4f} | "
                f"LR {scheduler.get_last_lr()[0]:.2e}"
            )

    return total_loss / max(1, len(dataloader))


# ---------------------------------------------------------------------------
# 10. Small smoke-test dataset
# ---------------------------------------------------------------------------
class DummySentimentDataset(Dataset):
    """Random variable-length batches for checking tensor shapes only."""

    def __init__(self, cfg: Config, n_samples: int = 64) -> None:
        generator = torch.Generator().manual_seed(42)
        self.data = torch.full(
            (n_samples, cfg.max_seq_len),
            fill_value=cfg.pad_token_id,
            dtype=torch.long,
        )
        lengths = torch.randint(
            low=8,
            high=cfg.max_seq_len + 1,
            size=(n_samples,),
            generator=generator,
        )
        for row, length in enumerate(lengths.tolist()):
            self.data[row, :length] = torch.randint(
                1,
                cfg.vocab_size,
                (length,),
                generator=generator,
            )
        self.labels = torch.randint(
            0,
            cfg.num_classes,
            (n_samples,),
            generator=generator,
        )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.data[index], self.labels[index]


if __name__ == "__main__":
    # This only verifies the computational graph. Random labels cannot measure
    # sentiment accuracy; connect a real tokenizer and dataset for training.
    cfg = Config(
        d_model=128,
        n_heads=4,
        d_ff=384,
        n_layers=2,
        max_seq_len=32,
        warmup_steps=4,
        epochs=1,
    )
    device = default_device()
    dataset = DummySentimentDataset(cfg)
    dataloader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )

    model = SentimentTransformer(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = get_scheduler(
        optimizer,
        warmup_steps=cfg.warmup_steps,
        total_steps=len(dataloader) * cfg.epochs,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_fn = get_loss_fn(cfg.label_smoothing)

    print(f"Device: {device}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    average_loss = train_epoch(
        model,
        dataloader,
        optimizer,
        scheduler,
        loss_fn,
        scaler,
        device,
        epoch=1,
    )
    print(f"Smoke-test loss: {average_loss:.4f}")
