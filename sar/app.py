import os, tempfile, time
import gradio as gr, numpy as np, uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from sar import detect, load_model

model = load_model(os.getenv("WEIGHTS", "best.pt"))
DEFAULT_CONF = 0.15  # set this to the value you pick from results_val.csv

def run_model(img):
    t = time.time()
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        img.save(f.name)
        preds = detect(model, f.name, sliced=True)
    return preds, time.time() - t

def render(state, conf):
    if not state: return None, "Upload a photo first.", []
    img, preds, secs = state
    out, crops = img.copy(), []
    d = ImageDraw.Draw(out)
    for s, (x1, y1, x2, y2) in [p for p in preds if p[0] >= conf]:
        d.rectangle([x1 - 4, y1 - 4, x2 + 4, y2 + 4], outline="red", width=max(3, img.width // 600))
        c = img.crop((max(x1 - 40, 0), max(y1 - 40, 0), min(x2 + 40, img.width), min(y2 + 40, img.height)))
        crops.append((c.resize((c.width * 4, c.height * 4)), f"#{len(crops)+1}  confidence {s:.2f}"))
    return out, f"**People found: {len(crops)}** (processed in {secs:.1f} s)", crops

def on_upload(img, conf):
    if img is None: return None, *render(None, conf)
    img = ImageOps.exif_transpose(img).convert("RGB")
    preds, secs = run_model(img)
    state = (img, preds, secs)
    return state, *render(state, conf)

with gr.Blocks(title="Search and rescue person finder") as demo:
    gr.Markdown("# Find people in drone photos")
    state = gr.State()
    inp = gr.Image(type="pil", label="Drone photo")
    conf = gr.Slider(0.05, 0.9, DEFAULT_CONF, step=0.01, label="Confidence threshold (lower finds more people)")
    count = gr.Markdown()
    out = gr.Image(label="Detections")
    gallery = gr.Gallery(label="Check each detection", columns=4, height="auto")
    inp.change(on_upload, [inp, conf], [state, out, count, gallery])
    conf.change(render, [state, conf], [out, count, gallery])

api = FastAPI()

@api.post("/predict")
def predict(file: UploadFile = File(...), conf: float = DEFAULT_CONF):
    try:
        img = ImageOps.exif_transpose(Image.open(file.file)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(400, "Not a readable image")
    preds, secs = run_model(img)
    det = [{"box": [round(v) for v in b], "confidence": round(float(s), 3)} for s, b in preds if s >= conf]
    return {"count": len(det), "detections": det, "seconds": round(secs, 2)}

app = gr.mount_gradio_app(api, demo, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
