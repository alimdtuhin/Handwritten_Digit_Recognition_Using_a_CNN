import json
import subprocess
import sys
import numpy as np
import pytest
import torch
from PIL import Image

from app import recognize
from predict import load_model
from train import fit, shift


def test_shift():
    x = torch.zeros(2,1,28,28)
    x[0,0,4,5] = x[1,0,0,27] = 1
    y = shift(x, torch.tensor([-2,1]), torch.tensor([2,-1]))
    assert y.sum() == 1 and y[0,0,6,3] == 1


@pytest.mark.parametrize("color", ["white", (0,0,0,0)])
def test_blank(color):
    assert recognize(Image.new("RGBA",(64,64),color), None)[2] == "Draw one digit first."


def test_cli_matches_ui():
    path = "examples/handwritten.png"
    preview, scores, message = recognize({"composite":Image.open(path)}, load_model())
    cli = json.loads(subprocess.check_output([sys.executable,"predict.py","--image",path]))
    assert preview.size == (224,224) and not message
    assert scores == pytest.approx(cli["scores"], abs=1e-6, rel=0)


@pytest.mark.parametrize("name", ["baseline","augmented"])
def test_resume(tmp_path, name):
    rng = np.random.default_rng(11)
    data = (rng.integers(0,256,(160,28,28),dtype=np.uint8), np.arange(160)%10)
    ids = np.arange(140), np.arange(140,160)
    fit(name,data,ids,2,tmp_path/"whole")
    fit(name,data,ids,1,tmp_path/"resume")
    fit(name,data,ids,2,tmp_path/"resume")
    a,b = [torch.load(tmp_path/f/name/"latest.pt") for f in ["whole","resume"]]
    assert a["epoch"] == b["epoch"] == 2 and a["best"] == b["best"]
    assert all(torch.equal(v,b["model"][k]) for k,v in a["model"].items())
