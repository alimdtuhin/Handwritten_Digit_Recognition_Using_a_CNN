import json
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from train import A, R, evaluate, network, torch


def save(fig, name):
    R.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(R/name, dpi=125)
    plt.close(fig)


def eda(data, ids):
    x, y = data[:2]
    fig, ax = plt.subplots()
    ax.bar(range(10), np.bincount(y[ids], minlength=10))
    ax.set(xticks=range(10), xlabel="Digit", ylabel="Training images")
    save(fig, "counts.png")
    fig, axes = plt.subplots(3, 10, figsize=(10, 4))
    rng = np.random.default_rng(42)
    for digit in range(10):
        for ax, i in zip(axes[:, digit], rng.choice(ids[y[ids]==digit], 3, replace=False)):
            ax.imshow(x[i], cmap="gray")
            ax.set_title(str(digit))
            ax.axis("off")
    save(fig, "gallery.png")


def report(data):
    x, y = data[2:]
    metrics = {}
    selected = json.loads((A/"manifest.json").read_text())["selected"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for column, name in enumerate(["baseline", "augmented"]):
        c = torch.load(A/name/"best.pt")
        model = network()
        model.load_state_dict(c["model"])
        _, clean, shifted, pred = evaluate(model, x, y)
        p = pred[:, 0]
        classes = classification_report(y, p, output_dict=True, zero_division=0)
        history = torch.load(A/name/"latest.pt")["history"]
        metrics[name] = dict(clean=clean, shifted=shifted, shift_minus_clean_pp=100*(shifted-clean),
                             macro_f1=classes["macro avg"]["f1-score"], epoch=c["epoch"],
                             seconds=sum(row["seconds"] for row in history), classes=classes)
        for ax, keys in zip(axes[:, column], [("loss","val_loss"), ("accuracy","clean","shifted")]):
            for key in keys:
                ax.plot([r["epoch"] for r in history], [r[key] for r in history], marker=".", label=key)
            ax.set(title=name, xlabel="Epoch")
            ax.legend()
        fig_cm, ax_cm = plt.subplots(1, 2, figsize=(13, 5))
        for ax, norm in zip(ax_cm, [None, "true"]):
            cm = confusion_matrix(y, p, normalize=norm)
            ConfusionMatrixDisplay(cm).plot(ax=ax, colorbar=False, values_format=".2f" if norm else "d")
            ax.set_title("Fraction within true digit" if norm else "Test images")
        save(fig_cm, name+"-confusion.png")
        if name == selected:
            cm = confusion_matrix(y, p)
            np.fill_diagonal(cm, 0)
            actual, predicted = np.unravel_index(cm.argmax(), cm.shape)
            ids = np.flatnonzero((y==actual)&(p==predicted))[:6]
            fig_err, axs = plt.subplots(1, len(ids), figsize=(9, 2))
            for ax, i in zip(np.atleast_1d(axs), ids):
                ax.imshow(x[i], cmap="gray")
                ax.set_title(f"Test #{i}")
                ax.axis("off")
            fig_err.suptitle(f"True {actual}, predicted {predicted} ({cm[actual,predicted]} cases)")
            save(fig_err, "errors.png")
            metrics["error_pair"] = [int(actual), int(predicted), int(cm[actual,predicted])]
    save(fig, "learning.png")
    (R/"metrics.json").write_text(json.dumps(metrics, indent=2))
    return {k:{a:b for a,b in v.items() if a!="classes"} for k,v in metrics.items() if isinstance(v,dict)}
