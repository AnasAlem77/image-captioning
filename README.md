# Image Captioning

Deep learning image captioning system using a pretrained CNN encoder (`ResNet50` / `VGG16`) and sequence decoders (`LSTM` / `Transformer Decoder`) with side-by-side preview rendering.

## Usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py --backbone resnet50 --decoder lstm --epochs 120
python caption.py --image data/sample_scene.png --output assets/caption_preview.png