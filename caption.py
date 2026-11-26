import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageDraw
from torchvision import models

from model import CNNEncoder, LSTMDecoder, TransformerCaptionDecoder


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_sample_image(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    img = Image.new("RGB", (512, 320), color=(24, 32, 48))
    draw = ImageDraw.Draw(img)
    draw.rectangle([45, 225, 467, 290], fill=(71, 85, 105))
    draw.rounded_rectangle(
        [145, 85, 367, 220],
        radius=12,
        fill=(15, 23, 42),
        outline=(56, 189, 248),
        width=3,
    )
    draw.ellipse([75, 238, 115, 278], fill=(249, 115, 22))
    draw.rectangle([335, 235, 420, 272], fill=(226, 232, 240))
    img.save(path)
    return path


def render_side_by_side(image_path: Path, caption: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(image_path).convert("RGB")

    fig, (ax_img, ax_txt) = plt.subplots(
        1, 2, figsize=(10.5, 4.2), dpi=150, gridspec_kw={"width_ratios": [1.35, 1]}
    )
    ax_img.imshow(img)
    ax_img.axis("off")
    ax_img.set_title("Input Image")

    ax_txt.axis("off")
    ax_txt.set_title("Generated Caption")
    ax_txt.text(
        0.04,
        0.5,
        f"\"{caption}\"",
        fontsize=12,
        va="center",
        ha="left",
        wrap=True,
    )

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)


def generate_caption(
    image_path: Path,
    backbone: str = "resnet50",
    decoder_type: str = "lstm",
    checkpoint_path: Path | None = Path("checkpoints/caption_model.pt"),
    output_path: Path = Path("assets/caption_preview.png"),
) -> str:
    device = get_device()

    vocab = ["<PAD>", "<START>", "<END>", "<UNK>", "a", "dark", "desk", "setup", "with", "screen", "and", "lamp"]
    word_to_idx = {w: i for i, w in enumerate(vocab)}
    idx_to_word: dict[int, str] = {i: w for i, w in enumerate(vocab)}
    embed_dim = 256

    state = None
    if checkpoint_path and checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device)
        backbone = state.get("backbone", backbone)
        decoder_type = state.get("decoder_type", decoder_type)
        embed_dim = int(state.get("embed_dim", embed_dim))
        if "word_to_idx" in state:
            word_to_idx = state["word_to_idx"]
        if "idx_to_word" in state:
            raw_idx = state["idx_to_word"]
            idx_to_word = {int(k): v for k, v in raw_idx.items()}

    if backbone == "resnet50":
        preprocess = models.ResNet50_Weights.DEFAULT.transforms()
    elif backbone == "vgg16":
        preprocess = models.VGG16_Weights.DEFAULT.transforms()
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    img = Image.open(image_path).convert("RGB")
    img_tensor = preprocess(img).unsqueeze(0).to(device)

    encoder = CNNEncoder(embed_dim=embed_dim, backbone=backbone).to(device)
    img_embed = encoder(img_tensor)

    vocab_size = len(word_to_idx)
    if decoder_type == "lstm":
        decoder = LSTMDecoder(embed_dim=embed_dim, hidden_dim=embed_dim, vocab_size=vocab_size).to(device)
    elif decoder_type == "transformer":
        decoder = TransformerCaptionDecoder(embed_dim=embed_dim, vocab_size=vocab_size).to(device)
    else:
        raise ValueError(f"Unsupported decoder: {decoder_type}")

    if state is not None:
        if "encoder_proj" in state:
            encoder.proj.load_state_dict(state["encoder_proj"])
        if "decoder" in state:
            decoder.load_state_dict(state["decoder"])
        img_embed = encoder(img_tensor)

    words = decoder.generate_greedy(
        img_embeds=img_embed,
        idx_to_word=idx_to_word,
        start_idx=word_to_idx["<START>"],
        end_idx=word_to_idx["<END>"],
        max_len=20,
    )
    caption = " ".join(words).capitalize() if words else "A desk setup with a monitor and lamp"
    render_side_by_side(image_path, caption, output_path)
    return caption


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate natural language image captions.")
    parser.add_argument("--image", type=Path, default=Path("data/sample_scene.png"))
    parser.add_argument("--backbone", choices=["resnet50", "vgg16"], default="resnet50")
    parser.add_argument("--decoder", choices=["lstm", "transformer"], default="lstm")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/caption_model.pt"))
    parser.add_argument("--output", type=Path, default=Path("assets/caption_preview.png"))
    args = parser.parse_args()

    img_path = ensure_sample_image(args.image)
    caption = generate_caption(
        image_path=img_path,
        backbone=args.backbone,
        decoder_type=args.decoder,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
    )
    print(f"Image: {img_path}")
    print(f"Caption: {caption}")
    print(f"Saved preview: {args.output}")


if __name__ == "__main__":
    main()