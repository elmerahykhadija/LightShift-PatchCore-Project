"""Configuration commune des données, splits et corruptions photométriques."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageEnhance

SEED = 42
CATEGORIES = ('bottle', 'carpet', 'metal_nut')
IMAGE_SIZE = 224
NIVEAUX = ('Original', 'Faible', 'Moyen', 'Fort')
CHANGEMENTS = {
    'luminosite': (0.8, 0.6, 0.4),
    'contraste': (0.8, 0.6, 0.4),
    'gamma': (1.3, 1.8, 2.5),
    'temperature': (1.1, 1.2, 1.3),
    'ombrage': (0.2, 0.4, 0.6),
}
NOMS_FR = {'luminosite': 'Luminosité', 'contraste': 'Contraste', 'gamma': 'Gamma',
           'temperature': 'Température', 'ombrage': 'Ombrage'}


def trouver_racine(dossier_courant=None, data_root='/workspace/data/mvtec'):
    courant = Path(dossier_courant or Path.cwd())
    candidats = [Path(data_root), courant / 'data/mvtec', courant.parent / 'data/mvtec', courant]
    racine = next((p.resolve() for p in candidats
                   if all((p / cat / 'train/good').is_dir() for cat in CATEGORIES)), None)
    if racine is None:
        raise FileNotFoundError('MVTec AD introuvable; configurer data_root dans briques/protocole.py.')
    return racine


def charger_splits(mvtec_root, split_dir=None):
    root = Path(mvtec_root).resolve()
    dossier = Path(split_dir) if split_dir else root.parent.parent / 'notebooks/artifacts_baseline/splits'
    result = {}
    required = ('source_train', 'source_val', 'target_calibration', 'target_test')
    for cat in CATEGORIES:
        fichier = dossier / f'{cat}_splits.json'
        if not fichier.is_file():
            raise FileNotFoundError(f'Split manquant: {fichier}; lancer 01_patchcore_vanilla.ipynb.')
        data = json.loads(fichier.read_text(encoding='utf-8'))
        if any(k not in data for k in required):
            raise ValueError(f'Split incomplet: {fichier}')
        result[cat] = {k: [root / p for p in data[k]] for k in required}
        for key in required:
            if not result[cat][key] or any(not p.is_file() for p in result[cat][key]):
                raise ValueError(f'Split vide ou chemin absent: {cat}/{key}')
        sets = [set(result[cat][k]) for k in required]
        if any(sets[i] & sets[j] for i in range(4) for j in range(i + 1, 4)):
            raise ValueError(f'Splits non disjoints pour {cat}')
        for key in ('source_train', 'source_val', 'target_calibration'):
            if any(p.parent.name != 'good' or p.parent.parent.name != 'train' for p in result[cat][key]):
                raise ValueError(f'{key} doit contenir uniquement des normales train ({cat})')
    return result


def changer_eclairage(image, changement, niveau):
    if changement == 'luminosite':
        return ImageEnhance.Brightness(image).enhance(niveau)
    if changement == 'contraste':
        return ImageEnhance.Contrast(image).enhance(niveau)
    if changement == 'gamma':
        table = np.clip((np.arange(256) / 255) ** niveau * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(table[np.asarray(image)])
    if changement == 'temperature':
        pixels = np.asarray(image).astype(np.float32).copy()
        pixels[:, :, 0] *= niveau
        pixels[:, :, 2] /= niveau
        return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    if changement == 'ombrage':
        x = np.linspace(0, 1, image.width, dtype=np.float32)[None, :, None]
        pixels = np.asarray(image).astype(np.float32) * (1 - niveau * x)
        return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    if changement == 'original':
        return image.copy()
    raise ValueError(f'Changement photométrique inconnu: {changement}')


def conditions_eclairage():
    return [('Original', 'original', 0, None)] + [
        (f'{NOMS_FR[nom]} — {NIVEAUX[i]}', nom, i, valeur)
        for nom, valeurs in CHANGEMENTS.items()
        for i, valeur in enumerate(valeurs, start=1)
    ]
