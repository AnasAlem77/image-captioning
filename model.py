import torch
import torch.nn as nn
from torchvision import models


class CNNEncoder(nn.Module):
    def __init__(self, embed_dim: int = 256, backbone: str = "resnet50"):
        super().__init__()
        if backbone == "resnet50":
            base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            in_features = base.fc.in_features
            base.fc = nn.Identity()
        elif backbone == "vgg16":
            base = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
            in_features = base.classifier[0].in_features
            base.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.backbone = base
        self.proj = nn.Linear(in_features, embed_dim)
        self.relu = nn.ReLU()

        for param in self.backbone.parameters():
            param.requires_grad = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.backbone(images)
        return self.relu(self.proj(features))


class LSTMDecoder(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int, vocab_size: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.init_h = nn.Linear(embed_dim, hidden_dim)
        self.init_c = nn.Linear(embed_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, img_embeds: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        h0 = torch.tanh(self.init_h(img_embeds)).unsqueeze(0)
        c0 = torch.tanh(self.init_c(img_embeds)).unsqueeze(0)
        tok_embeds = self.embedding(captions)
        outputs, _ = self.lstm(tok_embeds, (h0, c0))
        return self.fc_out(outputs)

    def generate_greedy(
        self,
        img_embeds: torch.Tensor,
        idx_to_word: dict[int, str],
        start_idx: int,
        end_idx: int,
        max_len: int = 20,
    ) -> list[str]:
        self.eval()
        h = torch.tanh(self.init_h(img_embeds)).unsqueeze(0)
        c = torch.tanh(self.init_c(img_embeds)).unsqueeze(0)
        curr_tok = torch.tensor([[start_idx]], device=img_embeds.device)

        words: list[str] = []
        with torch.no_grad():
            for _ in range(max_len):
                emb = self.embedding(curr_tok)
                out, (h, c) = self.lstm(emb, (h, c))
                logits = self.fc_out(out[:, -1, :])
                next_idx = int(logits.argmax(dim=-1).item())
                if next_idx == end_idx:
                    break
                word = idx_to_word.get(next_idx, "<UNK>")
                if word not in {"<START>", "<PAD>", "<UNK>"}:
                    words.append(word)
                curr_tok = torch.tensor([[next_idx]], device=img_embeds.device)
        return words


class TransformerCaptionDecoder(nn.Module):
    def __init__(self, embed_dim: int, vocab_size: int, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(128, embed_dim)
        layer = nn.TransformerDecoderLayer(
            d_model=embed_dim, nhead=nhead, batch_first=True
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.fc_out = nn.Linear(embed_dim, vocab_size)

    def forward(self, img_embeds: torch.Tensor, tgt_tokens: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = tgt_tokens.shape
        positions = (
            torch.arange(seq_len, device=tgt_tokens.device)
            .unsqueeze(0)
            .expand(batch_size, seq_len)
        )
        tgt = self.tok_emb(tgt_tokens) + self.pos_emb(positions)
        memory = img_embeds.unsqueeze(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            seq_len, device=tgt_tokens.device
        )
        out = self.decoder(tgt=tgt, memory=memory, tgt_mask=causal_mask)
        return self.fc_out(out)

    def generate_greedy(
        self,
        img_embeds: torch.Tensor,
        idx_to_word: dict[int, str],
        start_idx: int,
        end_idx: int,
        max_len: int = 20,
    ) -> list[str]:
        self.eval()
        curr = torch.tensor([[start_idx]], device=img_embeds.device)
        words: list[str] = []
        with torch.no_grad():
            for _ in range(max_len):
                logits = self.forward(img_embeds, curr)
                next_idx = int(logits[:, -1, :].argmax(dim=-1).item())
                if next_idx == end_idx:
                    break
                word = idx_to_word.get(next_idx, "<UNK>")
                if word not in {"<START>", "<PAD>", "<UNK>"}:
                    words.append(word)
                curr = torch.cat(
                    [curr, torch.tensor([[next_idx]], device=img_embeds.device)],
                    dim=1,
                )
        return words