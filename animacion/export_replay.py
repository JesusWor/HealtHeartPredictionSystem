"""Exporta las predicciones de Modelo2 v3 a replay.json para index.html.

Uso:
    python export_replay.py --data ../bidmc-ppg-and-respiration-dataset-1.0.0
    python export_replay.py --data ../bidmc-ppg-and-respiration-dataset-1.0.0 --records 05 12
    python export_replay.py --data ../bidmc-ppg-and-respiration-dataset-1.0.0 --max-windows 0

--max-windows es por registro (0 = todas las ventanas del registro).
Despues sirve la carpeta:  python -m http.server 8000

El visor consulta replay.meta.json cada 10 s y recarga si la version cambia.
"""
import argparse
import json
import traceback
from datetime import datetime
from pathlib import Path

import nbformat
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

NOTEBOOK_PATH = ROOT / "Modelo2_v3.ipynb"
CHECKPOINT_PATH = ROOT / "checkpointsModelo2_h64_l1_d2_in3_v3" / "best_model.pt"
OUTPUT_PATH = HERE / "replay.json"
META_PATH = HERE / "replay.meta.json"

FS = 125
WINDOW = 500
THRESHOLD = 0.5
BATCH = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_notebook_definitions():
    if not NOTEBOOK_PATH.exists():
        raise FileNotFoundError(f"No se encontro el notebook: {NOTEBOOK_PATH}")
    print("[INFO] Cargando definiciones del notebook...")
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    namespace = {"__name__": "notebook_export"}
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        source = cell.source.strip()
        if not source or "RUN_LAG_DIAGNOSTIC" in source:
            continue
        exec(compile(source, f"{NOTEBOOK_PATH}:cell_{index}", "exec"), namespace)
    required = ["BIDMCDataset", "BioMEMOximetryToECG", "build_default_heart_graph", "PATHOLOGY_NAMES"]
    missing = [s for s in required if s not in namespace]
    if missing:
        raise RuntimeError(f"Faltan definiciones en el notebook: {missing}")
    return namespace


def load_checkpoint():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"No se encontro el checkpoint: {CHECKPOINT_PATH}")
    print("[INFO] Cargando checkpoint...")
    return torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)


def build_model(namespace, checkpoint):
    args = checkpoint.get("args", {})
    if not isinstance(args, dict):
        args = vars(args)
    graph = namespace["build_default_heart_graph"](DEVICE)
    model = namespace["BioMEMOximetryToECG"](
        graph,
        input_dim=3,
        hidden_dim=args.get("hidden_dim", 64),
        n_leads=1,
        n_layers=args.get("n_layers", 1),
        dropout=args.get("dropout", 0.15),
        down=args.get("down", 2),
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


@torch.no_grad()
def predict_batch(model, xs):
    x = torch.stack(xs).to(DEVICE)  # [B, T, 3]
    out = model(x, return_aux=False)
    recon = out["ecg"].squeeze(-1).cpu().numpy()
    probs = torch.sigmoid(out["pathology_logits"]).cpu().numpy()
    return recon, probs


def group_windows(dataset, wanted, max_windows):
    groups = {}
    for idx, (rec_path, _) in enumerate(dataset.windows):
        name = Path(rec_path).name
        if wanted and name not in wanted and name.replace("bidmc", "") not in wanted:
            continue
        groups.setdefault(name, []).append(idx)
    if max_windows > 0:
        groups = {k: v[:max_windows] for k, v in groups.items()}
    return groups


def export_record(dataset, model, names, idxs):
    samples = [dataset[i] for i in idxs]
    signal = np.concatenate([s[1].squeeze(-1).numpy() for s in samples])

    recons, probs = [], []
    for k in range(0, len(samples), BATCH):
        r, p = predict_batch(model, [s[0] for s in samples[k:k + BATCH]])
        recons.append(r)
        probs.append(p)
    recons = np.concatenate(recons)
    probs = np.concatenate(probs)

    windows = []
    for j, (idx, sample) in enumerate(zip(idxs, samples)):
        labels = sample[2].numpy()
        valid = sample[3].numpy()
        windows.append({
            "i": int(dataset.windows[idx][1]),
            "recon": np.round(recons[j], 3).tolist(),
            "prob": {n: round(float(probs[j][c]), 4) for c, n in enumerate(names)},
            "pred": {n: int(probs[j][c] >= THRESHOLD) for c, n in enumerate(names)},
            "true": {n: (int(labels[c]) if bool(valid[c]) else None) for c, n in enumerate(names)},
        })
    return {"signal": np.round(signal, 3).tolist(), "windows": windows}


def main():
    parser = argparse.ArgumentParser(description="Exportar predicciones a replay.json")
    parser.add_argument("--data", type=Path, required=True, help="Ruta al dataset BIDMC")
    parser.add_argument("--records", nargs="*", default=None, help="Registros: 05 12 o bidmc05 bidmc12")
    parser.add_argument("--max-windows", type=int, default=30, help="Ventanas por registro; 0 = todas")
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"No existe el dataset: {args.data}")

    namespace = load_notebook_definitions()
    model = build_model(namespace, load_checkpoint())
    names = list(namespace["PATHOLOGY_NAMES"])

    dataset = namespace["BIDMCDataset"](
        root_dir=str(args.data), split="test", T=WINDOW, stride=WINDOW, seed=42
    )
    groups = group_windows(dataset, set(args.records or []), args.max_windows)
    if not groups:
        raise RuntimeError("Ningun registro coincide con la seleccion en el split de test.")

    records = []
    for name, idxs in groups.items():
        print(f"[INFO] {name}: {len(idxs)} ventanas")
        try:
            rec = export_record(dataset, model, names, idxs)
            rec["id"] = name
            records.append(rec)
        except Exception as error:
            print(f"[WARNING] Fallo en {name}: {error}")
            traceback.print_exc()

    version = datetime.now().strftime("%Y%m%d-%H%M%S")
    replay = {
        "version": version,
        "model": "BioMEMOximetryToECG v3",
        "fs": FS,
        "window": WINDOW,
        "threshold": THRESHOLD,
        "pathology_names": names,
        "records": records,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(replay, f, ensure_ascii=False)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "version": version,
            "updated_at": datetime.now().isoformat(),
            "total_records": len(records),
            "checkpoint": str(CHECKPOINT_PATH),
            "device": str(DEVICE),
        }, f, ensure_ascii=False, indent=2)

    print(f"[SUCCESS] {OUTPUT_PATH} | {len(records)} registros | version {version}")


if __name__ == "__main__":
    main()