import os

import gradio as gr
from PIL import Image
from predict import load_model, predict


def recognize(value, model):
    image = value.get("composite") if isinstance(value, dict) else value
    if image is None:
        return None, None, "Draw one digit first."
    try:
        preview, scores = predict(image, model)
    except ValueError as exc:
        return None, None, str(exc)
    return preview.resize((224,224), Image.Resampling.NEAREST), scores, ""


def build():
    model = load_model()
    with gr.Blocks(title="Digit reader") as demo:
        gr.Markdown("# Digit reader\nDraw one digit from 0 to 9 in black.")
        with gr.Row():
            pad = gr.Sketchpad(type="pil", format="png", fixed_canvas=True, canvas_size=(280,280), height=320,
                               brush=gr.Brush(colors=["#000000"], default_size=16, color_mode="fixed"),
                               layers=False, label="Drawing")
            preview = gr.Image(label="Pixels seen by the CNN · 28 × 28", height=320)
        with gr.Row():
            clear = gr.Button("Clear")
            run = gr.Button("Recognize", variant="primary")
        status = gr.Markdown()
        scores = gr.Label(num_top_classes=3, label="Top three model estimates")
        run.click(lambda value: recognize(value,model), pad, [preview,scores,status])
        clear.click(lambda: (None,None,None,""), None, [pad,preview,scores,status])
    return demo


if __name__ == "__main__":
    bypass = ",".join(filter(None, [os.environ.get("no_proxy"), os.environ.get("NO_PROXY"), "localhost", "127.0.0.1"]))
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = bypass
    build().launch(server_name="127.0.0.1", share=False)
