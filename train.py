"""Reproducible CPU experiment. All paths are relative to the project directory."""
import hashlib
import json
import os
import time
import urllib.request
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn

A = Path("artifacts")
R = Path("reports")
SHA = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
OFFSETS = [(-2, 0), (2, 0), (0, -2), (0, 2)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data():
    path = Path("data/mnist.npz")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".download")
        urllib.request.urlretrieve(URL, tmp)
        if digest(tmp) != SHA:
            raise ValueError("Download checksum mismatch")
        tmp.replace(path)
    if path.stat().st_size != 11490434 or digest(path) != SHA:
        raise ValueError("Corrupt data/mnist.npz. Move it aside and rerun.")
    with np.load(path, allow_pickle=False) as archive:
        data = tuple(archive[key] for key in ("x_train", "y_train", "x_test", "y_test"))
    for x, y, n in [(*data[:2], 60000), (*data[2:], 10000)]:
        if (x.shape != (n, 28, 28) or y.shape != (n,) or x.dtype != np.uint8
                or y.dtype != np.uint8 or set(np.unique(y)) != set(range(10))):
            raise ValueError("Unexpected MNIST schema")
    return data


def split(data, size):
    x, y, test, _ = data
    pool, val = train_test_split(np.arange(len(y)), test_size=5000, stratify=y, random_state=42)
    tr, _ = train_test_split(pool, train_size=size, stratify=y[pool], random_state=42)
    def hashes(images):
        return [hashlib.sha256(img).digest() for img in images]
    vh, th = hashes(x[val]), set(hashes(test))
    forbidden = set(vh) | th
    keep = np.array([h not in forbidden for h in hashes(x[tr])])
    A.mkdir(exist_ok=True)
    np.savez_compressed(A/"split.npz", train=tr[keep], validation=val, test=np.arange(len(test)),
                        excluded=tr[~keep], validation_matching_test=val[[h in th for h in vh]])
    return tr[keep], val


def network():
    return nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Linear(784, 10))


def pixels(x):
    return torch.from_numpy(x).float().unsqueeze(1).div_(255)


def shift(x, dx, dy):
    axis = torch.arange(28)
    sx = axis[None, None, :] - torch.as_tensor(dx).reshape(-1, 1, 1)
    sy = axis[None, :, None] - torch.as_tensor(dy).reshape(-1, 1, 1)
    valid = (sx >= 0) & (sx < 28) & (sy >= 0) & (sy < 28)
    sampled = x[torch.arange(len(x))[:, None, None], 0, sy.clamp(0, 27), sx.clamp(0, 27)]
    return (sampled * valid).unsqueeze(1)


@torch.inference_mode()
def evaluate(model, x, y):
    model.eval()
    predictions, loss = [], 0.
    for start in range(0, len(y), 128):
        batch = pixels(x[start:start+128])
        logits = model(batch)
        loss += nn.functional.cross_entropy(logits, torch.LongTensor(y[start:start+128]), reduction="sum").item()
        predictions.append(torch.stack([logits.argmax(1)] + [
            model(shift(batch, dx, dy)).argmax(1) for dx, dy in OFFSETS], dim=1).numpy())
    pred = np.concatenate(predictions)
    correct = pred == y[:, None]
    return loss/len(y), correct[:, 0].mean(), correct[:, 1:].mean(1).mean(), pred


def atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fit(name, data, indices, epochs, folder=A, pilot=False):
    x, y = data[:2]
    tr, val = indices
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = network()
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    shuffle = torch.Generator().manual_seed(43)
    aug = torch.Generator().manual_seed(44)
    dest = folder/name
    dest.mkdir(parents=True, exist_ok=True)
    latest = dest/"latest.pt"
    history, best, stale = [], -1., 0
    signature = hashlib.sha256(tr.tobytes()+val.tobytes()).hexdigest()
    if latest.exists():
        c = torch.load(latest)
        if signature != c["split"]:
            raise ValueError("Split changed. Move existing run checkpoints aside.")
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["optimizer"])
        shuffle.set_state(c["shuffle"])
        aug.set_state(c["augmentation"])
        torch.set_rng_state(c["rng"])
        history, best, stale = c["history"], c["best"], c["patience"]
    for epoch in range(len(history)+1, epochs+1):
        if stale >= 2:
            break
        start = time.perf_counter()
        model.train()
        total_loss = hits = 0
        for batch in torch.randperm(len(tr), generator=shuffle).split(128):
            ids = tr[batch.numpy()]
            inputs, labels = pixels(x[ids]), torch.LongTensor(y[ids])
            if name == "augmented":
                dx, dy = torch.randint(-2, 3, (2, len(ids)), generator=aug)
                inputs = shift(inputs, dx, dy)
            opt.zero_grad()
            logits = model(inputs)
            loss = nn.functional.cross_entropy(logits, labels)
            loss.backward()
            opt.step()
            total_loss += loss.item()*len(ids)
            hits += int((logits.argmax(1)==labels).sum())
        vl, clean, shifted, _ = evaluate(model, x[val], y[val])
        row = dict(epoch=epoch, loss=total_loss/len(tr), accuracy=hits/len(tr), val_loss=float(vl),
                   clean=float(clean), shifted=float(shifted), seconds=time.perf_counter()-start)
        history.append(row)
        score = float((clean+shifted)/2)
        improved = score > best
        best, stale = max(best, score), 0 if improved else stale+1
        state = dict(model=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch, rng=torch.get_rng_state(),
                     shuffle=shuffle.get_state(), augmentation=aug.get_state(), split=signature,
                     best=best, patience=stale, history=history)
        if improved:
            atomic(state, dest/"best.pt")
        atomic(state, latest)
    return history


def profile(data):
    import tempfile
    path = A/"profile.json"
    if path.exists():
        return json.loads(path.read_text())
    tr, val = split(data, 10000)
    with tempfile.TemporaryDirectory() as tmp:
        row = fit("augmented", data, (tr[:1000], val[:500]), 1, Path(tmp))[0]
    estimate = row["seconds"]*160
    result = dict(projected_seconds=estimate, size=5000 if estimate>900 else 10000,
                  epochs=4 if estimate>900 else 8)
    path.write_text(json.dumps(result, indent=2))
    return result


def select(config):
    names = ["baseline", "augmented"]
    states = [torch.load(A/name/"best.pt") for name in names]
    i = int(states[1]["best"] > states[0]["best"])
    atomic(states[i]["model"], A/"inference.pt")
    manifest = dict(selected=names[i], model_sha256=digest(A/"inference.pt"), data_sha256=SHA,
                    split_indices="artifacts/split.npz", split_sha256=digest(A/"split.npz"),
                    profile=config, seeds=dict(split=42, initialization=42, shuffle=43, augmentation=44),
                    versions={p:version(p) for p in ["torch","numpy","Pillow","scikit-learn","gradio","matplotlib"]},
                    preprocessing="Light canvas, dark ink, tight crop, aspect-fit to 20x20, geometric center on black 28x28, float32 /255.")
    (A/"manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    from analysis import eda, report
    data = load_data()
    config = profile(data)
    indices = split(data, config["size"])
    eda(data, indices[0])
    for name in ["baseline", "augmented"]:
        fit(name, data, indices, config["epochs"])
    select(config)
    report(data)
