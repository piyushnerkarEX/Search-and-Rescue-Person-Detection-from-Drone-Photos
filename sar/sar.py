"""python sar.py prepare | train | eval | errors   (run in this order)"""
import argparse, glob, os, random, shutil, time, xml.etree.ElementTree as ET
from pathlib import Path
import cv2, numpy as np, pandas as pd

TILE, OVERLAP, SEED = 640, 128, 42
DATA = Path("data")

def boxes_from_xml(path):
    out = []
    for o in ET.parse(path).getroot().iter("object"):
        b = o.find("bndbox")
        out.append([float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")])
    return out

def starts(size):
    if size <= TILE: return [0]
    s = list(range(0, size - TILE, TILE - OVERLAP))
    return s + [size - TILE]

def prepare(a):
    imgs = {Path(p).stem: p for p in glob.glob(f"{a.raw}/**/*", recursive=True)
            if p.lower().endswith((".jpg", ".jpeg", ".png"))}
    pairs = []
    for x in sorted(glob.glob(f"{a.raw}/**/*.xml", recursive=True)):
        p = imgs.get(Path(x).stem)
        if p is None: continue
        im = cv2.imread(p)
        if im is not None and im.shape[1] >= 1000 and boxes_from_xml(x):
            pairs.append((p, x))
    random.seed(SEED); random.shuffle(pairs)      # split FULL photos first
    n = len(pairs); i, j = int(0.7 * n), int(0.9 * n)
    splits = {"train": pairs[:i], "val": pairs[i:j], "test": pairs[j:]}
    print({k: len(v) for k, v in splits.items()})
    for split, items in splits.items():
        full = DATA / "full" / split; full.mkdir(parents=True, exist_ok=True)
        for p, x in items:
            shutil.copy(p, full / Path(p).name); shutil.copy(x, full / Path(x).name)
        if split == "test": continue               # test stays as full photos
        idir, ldir = DATA / "images" / split, DATA / "labels" / split
        idir.mkdir(parents=True, exist_ok=True); ldir.mkdir(parents=True, exist_ok=True)
        for p, x in items:
            im, gt = cv2.imread(p), boxes_from_xml(x)
            h, w = im.shape[:2]; pos, neg = [], []
            for y0 in starts(h):
                for x0 in starts(w):
                    lines = []
                    for bx1, by1, bx2, by2 in gt:
                        cx1, cy1 = max(bx1 - x0, 0), max(by1 - y0, 0)
                        cx2, cy2 = min(bx2 - x0, TILE), min(by2 - y0, TILE)
                        area = max(cx2 - cx1, 0) * max(cy2 - cy1, 0)
                        if area < 0.5 * (bx2 - bx1) * (by2 - by1) or area == 0: continue
                        lines.append(f"0 {(cx1+cx2)/2/TILE} {(cy1+cy2)/2/TILE} {(cx2-cx1)/TILE} {(cy2-cy1)/TILE}")
                    (pos if lines else neg).append((x0, y0, lines))
            # keep every tile with a person, plus some background to limit false alarms
            for x0, y0, lines in pos + random.sample(neg, min(len(neg), max(3, len(pos)))):
                name = f"{Path(p).stem}_{x0}_{y0}"
                tile = im[y0:y0 + TILE, x0:x0 + TILE]
                tile = cv2.copyMakeBorder(tile, 0, TILE - tile.shape[0], 0, TILE - tile.shape[1], 0)
                cv2.imwrite(str(idir / f"{name}.jpg"), tile)
                (ldir / f"{name}.txt").write_text("\n".join(lines))
    (DATA / "data.yaml").write_text(
        f"path: {DATA.resolve()}\ntrain: images/train\nval: images/val\nnames: {{0: person}}\n")

def train(a):
    from ultralytics import YOLO
    last = Path(a.project) / "yolov8s_tiles/weights/last.pt"
    if last.exists():                              # continue after a Colab disconnect
        YOLO(str(last)).train(resume=True)
    else:
        YOLO("yolov8s.pt").train(data=str(DATA / "data.yaml"), imgsz=TILE, epochs=a.epochs,
            batch=16, patience=10, project=a.project, name="yolov8s_tiles", seed=SEED,
            flipud=0.5, degrees=10, save_period=5)

def load_model(weights):
    import torch
    from sahi import AutoDetectionModel
    return AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=weights,
        confidence_threshold=0.01, image_size=TILE,
        device="cuda:0" if torch.cuda.is_available() else "cpu")

def detect(model, path, sliced):
    from sahi.predict import get_prediction, get_sliced_prediction
    if sliced:
        r = get_sliced_prediction(path, model, slice_height=TILE, slice_width=TILE,
            overlap_height_ratio=OVERLAP / TILE, overlap_width_ratio=OVERLAP / TILE,
            postprocess_type="NMS", postprocess_match_metric="IOS",
            postprocess_match_threshold=0.5, verbose=0)
    else:
        r = get_prediction(path, model, verbose=0)
    return sorted([(p.score.value, p.bbox.to_xyxy()) for p in r.object_prediction_list], reverse=True)

def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - w*h
    return w*h/u if u else 0

def match(preds, gt):
    """Greedy matching at IoU 0.5. Returns (hit flags per prediction, found GT indexes)."""
    used, hits = set(), []
    for _, box in preds:
        best = max((g for g in range(len(gt)) if g not in used),
                   key=lambda g: iou(box, gt[g]), default=None)
        ok = best is not None and iou(box, gt[best]) >= 0.5
        if ok: used.add(best)
        hits.append(ok)
    return hits, used

def photos(split):
    for x in sorted((DATA / "full" / split).glob("*.xml")):
        p = next(q for q in x.parent.glob(x.stem + ".*") if q.suffix.lower() != ".xml")
        yield str(p), boxes_from_xml(x)

def evaluate(a):
    model = load_model(a.weights); rows = []
    for name, sliced in (("full image", False), ("SAHI tiles", True)):
        scored, total, t = [], 0, time.time()
        items = list(photos(a.split))
        for path, gt in items:
            preds = detect(model, path, sliced); hits, _ = match(preds, gt)
            scored += [(s, h) for (s, _), h in zip(preds, hits)]; total += len(gt)
        secs = (time.time() - t) / len(items)
        scored.sort(reverse=True)
        tp = np.cumsum([h for _, h in scored]); k = np.arange(1, len(scored) + 1)
        rec = np.r_[0, tp / total]; pre = np.r_[1, tp / k]
        pre = np.maximum.accumulate(pre[::-1])[::-1]
        ap = float(np.sum(np.diff(rec) * pre[1:]))
        for c in (0.05, 0.1, 0.15, 0.25, 0.4, 0.5):
            keep = [h for s, h in scored if s >= c]
            rows.append(dict(method=name, conf=c, recall=sum(keep) / total,
                precision=sum(keep) / max(len(keep), 1), mAP50=ap, sec_per_photo=secs))
    df = pd.DataFrame(rows).round(3); print(df.to_string(index=False))
    df.to_csv(f"results_{a.split}.csv", index=False)

def crop(im, box, pad=100):
    x1, y1, x2, y2 = map(int, box)
    c = im[max(y1-pad, 0):y2+pad, max(x1-pad, 0):x2+pad].copy()
    ox, oy = max(x1-pad, 0), max(y1-pad, 0)
    cv2.rectangle(c, (x1-ox, y1-oy), (x2-ox, y2-oy), (0, 0, 255), 2)
    return c

def errors(a):
    model = load_model(a.weights); misses, alarms, drawn = [], [], []
    for path, gt in photos("test"):
        preds = [p for p in detect(model, path, True) if p[0] >= a.conf]
        hits, used = match(preds, gt)
        misses += [(path, g) for i, g in enumerate(gt) if i not in used]
        alarms += [(s, path, b) for (s, b), h in zip(preds, hits) if not h]
        if len(drawn) < 6:
            im = cv2.imread(path)
            for s, b in preds:
                x1, y1, x2, y2 = map(int, b)
                cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), 6)
                cv2.putText(im, f"{s:.2f}", (x1, y1 - 8), 0, 1.5, (0, 0, 255), 3)
            drawn.append(cv2.resize(im, (1333, 1000)))
    os.makedirs("errors", exist_ok=True)
    random.seed(SEED); random.shuffle(misses); alarms.sort(reverse=True)
    for i, (p, b) in enumerate(misses[:10]):
        cv2.imwrite(f"errors/miss_{i+1}.jpg", crop(cv2.imread(p), b))
    for i, (s, p, b) in enumerate(alarms[:10]):
        cv2.imwrite(f"errors/false_{i+1}.jpg", crop(cv2.imread(p), b))
    while len(drawn) % 2: drawn.append(np.zeros_like(drawn[0]))
    cv2.imwrite("val_predictions.jpg", np.vstack([np.hstack(drawn[i:i+2]) for i in range(0, len(drawn), 2)]))
    print(f"{len(misses)} misses, {len(alarms)} false alarms")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "train", "eval", "errors"])
    ap.add_argument("--raw", default="raw"); ap.add_argument("--project", default="runs")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--split", default="test", choices=["val", "test"]); ap.add_argument("--conf", type=float, default=0.15)
    a = ap.parse_args()
    {"prepare": prepare, "train": train, "eval": evaluate, "errors": errors}[a.cmd](a)
