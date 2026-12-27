import base64
from collections import deque
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse
from PIL import Image, ImageDraw
from scipy.ndimage import label, find_objects
from scipy.ndimage import gaussian_filter
from torchvision.models import resnet18, ResNet18_Weights
from torchvision import transforms
from notebooks.briques.protocole import CATEGORIES, IMAGE_SIZE, charger_splits, conditions_eclairage, changer_eclairage
from notebooks.briques.b2_alignement import calculer_stats, aligner_instance
from notebooks.briques.b3_conformal import seuil_conforme

app = FastAPI(title="LightShift-PatchCore")
root = Path(__file__).resolve().parents[1]
lights = conditions_eclairage()
history = deque(maxlen=100)
profiles = {}
lock = Lock()
weights = ResNet18_Weights.DEFAULT
prepare = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(),
                              transforms.Normalize(weights.transforms().mean, weights.transforms().std)])


@app.get("/")
def index():
    return FileResponse(root / "app/index.html")


@app.get("/health")
def health():
    return dict(status="healthy", model_loaded=bool(network.cache_info().currsize),
                lights=[x[0] for x in lights], categories=CATEGORIES)


@app.get("/metrics")
def metrics():
    with lock:
        return dict(history=list(history), calibrations=list(profiles.values()))


@lru_cache
def network():
    return torch.nn.Sequential(*list(resnet18(weights=weights).children())[:7]).eval()


@torch.inference_mode()
def patches(image, light=0):
    _, key, _, value = lights[light]
    x = prepare(changer_eclairage(image, key, value)).unsqueeze(0)
    model = network()
    a = model[:6](x)
    b = F.interpolate(model[6](a), size=a.shape[-2:], mode="bilinear", align_corners=False)
    return torch.cat([a,b],1)[0].flatten(1).T.numpy()


def score(p, bank):
    distances = torch.cdist(torch.from_numpy(p), bank).amin(1)
    return float(distances.max()), distances


@lru_cache
def reference(cat):
    splits = charger_splits(root / "data/mvtec")[cat]
    def extract(path):
        with Image.open(path) as im:
            return patches(im.convert("RGB"))
    stats = calculer_stats(np.concatenate([extract(p) for p in splits["source_train"]]))
    banks = {name: torch.from_numpy(np.load(root / "models" / f"banque_{prefix}{cat}.npy").astype("float32"))
             for name, prefix in [("Vanilla",""),("B1","B1_")]}
    validation = [extract(p) for p in splits["source_val"]]
    thresholds = {}
    for name in ("Vanilla","B1","B2"):
        bank = banks.get(name,banks["Vanilla"])
        scores = [score(aligner_instance(p,*stats) if name=="B2" else p,bank)[0] for p in validation]
        thresholds[name] = float(np.quantile(scores,.95))
    return banks, stats, thresholds


def read(file):
    try:
        with Image.open(file.file) as im:
            return im.convert("RGB")
    except (OSError,ValueError):
        raise HTTPException(422,"Image illisible")


def context(cat, light):
    if cat not in CATEGORIES or not 0 <= light < len(lights):
        raise HTTPException(422,"Catégorie ou éclairage invalide")
    try:
        return reference(cat)
    except (OSError,RuntimeError,ValueError) as e:
        raise HTTPException(503,f"Chargement des données ou du modèle impossible : {e}")


@app.post("/calibrate")
def calibrate(images:list[UploadFile], cat:str=Form(), light:int=Form()):
    if len(images)<19:
        raise HTTPException(422,"19 images normales minimum pour α = 5 %")
    with lock:
        banks, stats, _ = context(cat,light)
        start = perf_counter()
        return fit_profile([patches(read(f),light) for f in images], cat, light, banks, stats, start)


def fit_profile(raw, cat, light, banks, stats, start):
    profile = dict(cat=cat,light=light,n=len(raw))
    for name in ("B3","B2+B3"):
        values = [score(p if name=="B3" else aligner_instance(p,*stats),banks["Vanilla"])[0] for p in raw]
        profile[name] = seuil_conforme(values)
    profile["seconds"] = round(perf_counter()-start,2)
    profiles[cat,light] = profile
    return profile


@app.post("/predict")
def predict(image:UploadFile, cat:str=Form(), light:int=Form(), method:str=Form()):
    if method not in ("B1","B2","B3","B2+B3"):
        raise HTTPException(422,"Méthode inconnue")
    with lock:
        banks, stats, thresholds = context(cat,light)
        if "B3" in method and (cat,light) not in profiles:
            start_cal = perf_counter()
            paths = charger_splits(root / "data/mvtec")[cat]["target_calibration"]
            if len(paths) < 19 or any(path.parent.name != "good" for path in paths):
                raise HTTPException(503,"Calibration MVTec insuffisante ou invalide")
            raw = []
            for path in paths:
                with Image.open(path) as normal:
                    raw.append(patches(normal.convert("RGB"), light))
            fit_profile(raw, cat, light, banks, stats, start_cal)
        start = perf_counter()
        rgb = read(image)
        p = patches(rgb,light)
        row = dict(cat=cat,light=light,method=method,original=score(patches(rgb),banks["Vanilla"])[0])
        maps = {}
        for name in ("Vanilla",method):
            x = aligner_instance(p,*stats) if "B2" in name else p
            val,d = score(x,banks.get(name,banks["Vanilla"]))
            threshold = (profiles[cat,light] if "B3" in name else thresholds)[name]
            row[name] = dict(score=val,threshold=threshold,defect=val>threshold if "B3" in name else val>=threshold)
            side = int(d.numel()**.5)
            heat = F.interpolate(d.reshape(1,1,side,side),size=(224,224),mode="bilinear",align_corners=False)
            maps[name] = gaussian_filter(heat[0,0].numpy(),2)
        row["ms"] = round(1000*(perf_counter()-start))
        history.appendleft(row)
        base = changer_eclairage(rgb,lights[light][1],lights[light][3]).resize((224,224))
        images = {}
        peak = max(float(m.max()) for m in maps.values()) or 1
        for name,m in maps.items():
            output = base.copy()
            if row[name]["defect"]:
                # Le seuil image décide de l'alerte. Les pics locaux en indiquent la position.
                regions, _ = label(m >= m.max() * 0.85, structure=np.ones((3,3)))
                draw = ImageDraw.Draw(output)
                for y, x in find_objects(regions):
                    box = (max(0,x.start-5), max(0,y.start-5),
                           min(output.width-1,x.stop+4), min(output.height-1,y.stop+4))
                    draw.rectangle(box, outline="white", width=4)
                    draw.rectangle(box, outline="#ed243b", width=3)
            mask = Image.fromarray((180*(m/peak)**4).astype("uint8"))
            buf = BytesIO()
            Image.composite(Image.new("RGB",base.size,"orangered"),output,mask).save(buf,"PNG")
            images[name] = base64.b64encode(buf.getvalue()).decode()
        return dict(**row,maps=images)
