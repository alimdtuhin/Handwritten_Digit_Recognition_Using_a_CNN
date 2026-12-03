import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from train import network, pixels, digest

ROOT = Path(__file__).resolve().parent


def prepare(image):
    rgba = image.convert("RGBA")
    gray = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("L")
    ink = ImageOps.invert(gray)
    bounds = ink.point(lambda p: 255 if p > 24 else 0).getbbox()
    if not bounds:
        raise ValueError("Draw one digit first.")
    digit = ink.crop(bounds)
    scale = 20/max(digit.size)
    digit = digit.resize(tuple(max(1, round(d*scale)) for d in digit.size), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28,28))
    canvas.paste(digit, ((28-digit.width)//2, (28-digit.height)//2))
    return canvas


def load_model():
    folder = ROOT/"artifacts"
    path = folder/"inference.pt"
    if digest(path) != json.loads((folder/"manifest.json").read_text())["model_sha256"]:
        raise ValueError("Inference checkpoint checksum mismatch")
    model = network()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


@torch.inference_mode()
def predict(image, model):
    preview = prepare(image)
    probs = model(pixels(np.array(preview)[None])).softmax(1)[0].tolist()
    return preview, {str(i):p for i,p in enumerate(probs)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    _, scores = predict(Image.open(args.image), load_model())
    print(json.dumps(dict(digit=max(scores, key=scores.get), scores=scores)))
