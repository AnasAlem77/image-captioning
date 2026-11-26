import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torchvision import models

from model import CNNEncoder, LSTMDecoder, TransformerCaptionDecoder


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_training_samples(data_dir: Path) -> list[tuple[Path, str]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    samples_spec = [
        (
            data_dir / "sample_scene.png",
            "a dark desk setup with a glowing screen and warm lamp",
            (24, 32, 48),
            (56, 189, 248),
            (249, 115, 22),
        ),
        (
            data_dir / "bright_workspace.png",
            "a bright wooden desk with a monitor and keyboard",
            (241, 245, 249),
            (30, 41, 59),
            (14, 165, 233),
        ),
        (
            data_dir / "minimal_studio.png",
            "a minimal studio desk with a display and lamp",
            (17, 24, 39),
            (168, 85, 247),
            (34, 197, 94),
        ),
    ]

    prepared: list[tuple[Path, str]] = []
    for img_path, caption, bg_color, screen_color, accent_color in samples_spec:
        if not img_path.exists():
            img = Image.new("RGB", (512, 320), color=bg_color)
            draw = ImageDraw.Draw(img)
            draw.rectangle([45, 225, 467, 290], fill=(71, 85, 105))
            draw.rounded_rectangle(
                [145, 85, 367, 220],
                radius=12,
                fill=(15, 23, 42),
                outline=screen_color,
                width=3,
            )
            draw.ellipse([75, 238, 115, 278], fill=accent_color)
            draw.rectangle([335, 235, 420, 272], fill=(226, 232, 240))
            img.save(img_path)
        prepared.append((img_path, caption))

    # Optional external captions file: data/captions.json -> [{"image": "path.png", "caption": "..."}]
    external_json = data_dir / "captions.json"
    if external_json.exists():
        extra = json.loads(external_json.read_text(encoding="utf-8"))
        for entry in extra:
            p = Path(entry["image"])
            if not p.is_absolute():
                p = data_dir / p
            if p.exists() and entry.get("caption"):
                prepared.append((p, entry["caption"].strip().lower()))

    return prepared


def build_vocab(captions: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    specials = ["<PAD>", "<START>", "<END>", "<UNK>"]
    tokens: list[str] = []
    for cap in captions:
        for tok in cap.lower().split():
            if tok not in tokens:
                tokens.append(tok)

    full_vocab = specials + tokens
    word_to_idx = {w: i for i, w in enumerate(full_vocab)}
    idx_to_word = {i: w for i, w in enumerate(full_vocab)}
    return word_to_idx, idx_to_word


def encode_caption(caption: str, word_to_idx: dict[str, int]) -> list[int]:
    unk = word_to_idx["<UNK>"]
    start = word_to_idx["<START>"]
    end = word_to_idx["<END>"]
    words = [word_to_idx.get(tok, unk) for tok in caption.lower().split()]
    return [start] + words + [end]


def train_model(
    backbone: str = "resnet50",
    decoder_type: str = "lstm",
    epochs: int = 120,
    lr: float = 2e-3,
    data_dir: Path = Path("data"),
    checkpoint_out: Path = Path("checkpoints/caption_model.pt"),
) -> None:
    device = get_device()
    samples = build_training_samples(data_dir)
    word_to_idx, idx_to_word = build_vocab([c for _, c in samples])
    pad_idx = word_to_idx["<PAD>"]

    if backbone == "resnet50":
        preprocess = models.ResNet50_Weights.DEFAULT.transforms()
    elif backbone == "vgg16":
        preprocess = models.VGG16_Weights.DEFAULT.transforms()
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    encoder = CNNEncoder(embed_dim=256, backbone=backbone).to(device)
    if decoder_type == "lstm":
        decoder = LSTMDecoder(embed_dim=256, hidden_dim=256, vocab_size=len(word_to_idx)).to(device)
    elif decoder_type == "transformer":
        decoder = TransformerCaptionDecoder(embed_dim=256, vocab_size=len(word_to_idx)).to(device)
    else:
        raise ValueError(f"Unsupported decoder: {decoder_type}")

    # Precompute frozen CNN visual embeddings for fast training on Apple Silicon
    encoded_pairs: list[tuple[torch.Tensor, list[int]]] = []
    for img_path, cap_text in samples:
        img = Image.open(img_path).convert("RGB")
        tensor = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = encoder.backbone(tensor)
        encoded_pairs.append((feat, encode_caption(cap_text, word_to_idx)))

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    params = list(encoder.proj.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    encoder.proj.train()
    decoder.train()

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for raw_feat, seq in encoded_pairs:
            img_embed = encoder.relu(encoder.proj(raw_feat))
            inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            target = torch.tensor([seq[1:]], dtype=torch.long, device=device)

            optimizer.zero_grad()
            logits = decoder(img_embed, inp)
            loss = criterion(logits.reshape(-1, logits.size(-1)), target.reshape(-1))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        if epoch % 30 == 0 or epoch == 1:
            avg_loss = total_loss / max(1, len(encoded_pairs))
            print(f"Epoch [{epoch}/{epochs}] - Loss: {avg_loss:.4f}")

    checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "backbone": backbone,
            "decoder_type": decoder_type,
            "embed_dim": 256,
            "word_to_idx": word_to_idx,
            "idx_to_word": idx_to_word,
            "encoder_proj": encoder.proj.state_dict(),
            "decoder": decoder.state_dict(),
        },
        checkpoint_out,
    )
    print(f"Saved checkpoint to: {checkpoint_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train image captioning sequence decoder.")
    parser.add_argument("--backbone", choices=["resnet50", "vgg16"], default="resnet50")
    parser.add_argument("--decoder", choices=["lstm", "transformer"], default="lstm")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/caption_model.pt"))
    args = parser.parse_args()

    train_model(
        backbone=args.backbone,
        decoder_type=args.decoder,
        epochs=args.epochs,
        lr=args.lr,
        data_dir=args.data_dir,
        checkpoint_out=args.output,
    )


if __name__ == "__main__":
    main()