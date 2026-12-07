"""
dl_utils.py: utilidades compartidas por los notebooks del proyecto.

Aquí solo va el código de apoyo (semillas, dispositivo, estilo y gráficas reutilizables).
Los modelos, los loops de entrenamiento y la evaluación los dejé dentro de cada notebook
para que se puedan leer paso a paso.
"""

# Las anotaciones de tipo quedan como texto y no se evalúan; así `str | None` no da error en Python < 3.10.
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator

# ---------------------------------------------------------------------------
# Rutas del proyecto
# ---------------------------------------------------------------------------
# Las rutas salen de la carpeta de este archivo (la raíz del proyecto) y no dependen del directorio de trabajo.
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"  # datasets descargados y sus versiones procesadas o en caché
MODELS_DIR = ROOT / "models"  # checkpoints (.pt) de los modelos
RESULTS_DIR = ROOT / "results"  # métricas finales en JSON (save_json / load_json)
FIGURES_DIR = ROOT / "figures"  # gráficas en PNG (savefig)
# Las carpetas se crean al importar el módulo, así los notebooks pueden guardar sin revisar si existen;
# exist_ok=True evita el error cuando ya están creadas.
for _d in (DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Paleta (validada para daltonismo) y estilo de las gráficas
# ---------------------------------------------------------------------------
# Orden fijo: la serie 1 siempre es azul, la 2 naranja, etc.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Colores neutros: casi negro para títulos y etiquetas, gris medio para ticks, anotaciones y líneas
# de referencia, y gris muy claro para el grid, así no distrae de los datos.
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"

# Secuencial (magnitud, p. ej. matriz de confusión): un solo tono, claro -> oscuro
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
# Divergente (polaridad, p. ej. correlaciones): azul <-> gris neutro <-> rojo
# from_list reparte los colores a distancias iguales, así que el gris queda en el centro: con vmin=-1
# y vmax=1 (como se usa en los notebooks) corresponde a una correlación de 0.
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#1757ac", "#84b9f3", "#efefef", "#f39a9b", "#c22f30"])


def set_style() -> None:
    """Estilo común de las gráficas: líneas delgadas, grid muy claro y sin borde arriba ni a la derecha."""
    plt.rcParams.update({
        "figure.dpi": 110,                          # resolución en pantalla
        "savefig.dpi": 140,                         # resolución de los PNG de figures/
        "savefig.bbox": "tight",                    # recorta los márgenes vacíos al guardar
        "axes.prop_cycle": plt.cycler(color=PALETTE),
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": TEXT_PRIMARY,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT_PRIMARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,                     # el grid queda detrás de las barras y las líneas
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "text.color": TEXT_PRIMARY,
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        "legend.frameon": False,
        "font.size": 10,
    })


# ---------------------------------------------------------------------------
# Reproducibilidad y dispositivo
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """Fija las semillas de python, numpy y torch para que los resultados se puedan repetir."""
    # Cada librería tiene su propio generador de números aleatorios, por eso se fijan las tres.
    # torch.use_deterministic_algorithms no se activa, así que en GPU puede haber pequeñas diferencias
    # entre corridas.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Solo afecta a procesos que se lancen después: este intérprete ya fijó su semilla de hash al arrancar.
    os.environ["PYTHONHASHSEED"] = str(seed)
    # torch.manual_seed ya fija la semilla de CUDA; esta línea solo lo deja explícito.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Devuelve la GPU de NVIDIA (CUDA, p. ej. Colab) si hay; si no, la de Apple (MPS), y si tampoco, la CPU."""
    # Con prefer_gpu=False se usa la CPU aunque haya una GPU disponible.
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_gpu and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_params(model: torch.nn.Module) -> int:
    """Número de parámetros entrenables."""
    # numel() = cantidad de valores en cada tensor; no se cuentan los congelados (requires_grad=False).
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Guardado de resultados y figuras
# ---------------------------------------------------------------------------
def save_json(obj: dict, name: str) -> Path:
    """Guarda `obj` como JSON en results/<name> y devuelve la ruta del archivo.

    `obj` debe tener solo tipos nativos de Python: json no sabe serializar np.int64 ni np.float32.
    """
    path = RESULTS_DIR / name
    # indent=2 deja el archivo legible; ensure_ascii=False guarda tildes y símbolos como "×" tal cual
    # (con el valor por defecto, json los escribiría como secuencias de escape Unicode).
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    return path


def load_json(name: str) -> dict:
    """Lee un JSON de results/ (p. ej. el notebook 04 carga así las métricas que guardó el 03)."""
    return json.loads((RESULTS_DIR / name).read_text())


def savefig(fig: plt.Figure, name: str) -> None:
    """Guarda la figura en figures/<name>.png (el README usa las figuras de esa carpeta)."""
    # dpi y bbox no se pasan aquí porque salen de set_style() (savefig.dpi y savefig.bbox).
    fig.savefig(FIGURES_DIR / f"{name}.png")


# ---------------------------------------------------------------------------
# Gráficas reutilizables
# ---------------------------------------------------------------------------
def plot_history(history: dict, metric: str | None = "acc", metric_label: str = "Accuracy",
                 title: str = "", best_epoch: int | None = None) -> plt.Figure:
    """Curvas de entrenamiento en train y validación: la pérdida (loss) y, si se pide, una métrica.

    `history` debe tener las listas 'train_loss' y 'val_loss' y, si se pide una métrica, también
    'train_<metric>' y 'val_<metric>' (un valor por época).
    """
    n = 2 if metric else 1                       # un panel para la pérdida y otro para la métrica
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4))
    axes = np.atleast_1d(axes)
    epochs = np.arange(1, len(history["train_loss"]) + 1)   # las épocas se cuentan desde 1

    pairs = [("loss", "Pérdida (loss)")] + ([(metric, metric_label)] if metric else [])
    for ax, (key, label) in zip(axes, pairs):
        ax.plot(epochs, history[f"train_{key}"], color=PALETTE[0], label="Entrenamiento")
        ax.plot(epochs, history[f"val_{key}"], color=PALETTE[1], label="Validación")
        if best_epoch is not None:
            # línea vertical en la mejor época (la del checkpoint)
            ax.axvline(best_epoch, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
            ax.annotate("mejor época", xy=(best_epoch, ax.get_ylim()[1]),
                        xytext=(4, -12), textcoords="offset points",
                        fontsize=8, color=TEXT_SECONDARY)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # solo épocas enteras en el eje
        ax.set_xlabel("Época")
        ax.set_ylabel(label)
        ax.set_title(f"{label} por época")
        ax.legend()
    if title:
        fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm: np.ndarray, labels: list[str], title: str = "Matriz de confusión",
                          normalize: bool = False, ax: plt.Axes | None = None,
                          rotate_xticks: int = 0) -> plt.Axes:
    """Dibuja la matriz de confusión con una escala secuencial de un solo tono.

    Con normalize=True cada fila suma 1, así que la diagonal es el recall de cada clase.
    """
    if ax is None:
        # el tamaño crece con el número de clases para que los números quepan en las celdas
        _, ax = plt.subplots(figsize=(1.0 + 0.7 * len(labels), 0.8 + 0.6 * len(labels)))
    data = cm.astype(float) / cm.sum(axis=1, keepdims=True) if normalize else cm
    im = ax.imshow(data, cmap=SEQ_CMAP, vmin=0, vmax=1 if normalize else data.max())
    ax.grid(False)
    ax.set_xticks(range(len(labels)), labels, rotation=rotate_xticks,
                  ha="right" if rotate_xticks else "center")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Valor real")
    ax.set_title(title)
    # texto blanco sobre las celdas oscuras y oscuro sobre las claras, para que siempre se lea
    thresh = (1 if normalize else data.max()) * 0.55
    fontsize = 10 if len(labels) <= 5 else 8.5
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            txt = f"{data[i, j]:.2f}" if normalize else f"{int(data[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=fontsize,
                    color="white" if data[i, j] > thresh else TEXT_PRIMARY)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 label="Fracción de la clase real" if normalize else "Número de ejemplos")
    return ax


def draw_architecture(blocks: list[tuple[str, str]], title: str = "",
                      highlight: set[int] | None = None, outside: set[int] | None = None) -> plt.Figure:
    """Dibuja un diagrama simple de la arquitectura: una caja por bloque y flechas entre ellas.

    blocks: lista de (nombre, detalle), p. ej. ("Linear", "36 → 128").
    highlight: índices de los bloques que se resaltan (p. ej. la capa de salida).
    outside: índices de los bloques que no son capas del modelo (p. ej. un softmax que solo se aplica
        al predecir). Se dibujan en gris, con borde punteado y la nota "fuera del modelo".
    """
    highlight = highlight or set()
    outside = outside or set()
    n = len(blocks)
    fig, ax = plt.subplots(figsize=(max(8, 1.55 * n), 2.3))
    ax.set_xlim(0, n)                            # cada bloque ocupa una unidad de ancho
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, (name, detail) in enumerate(blocks):
        if i in outside:
            color, style = TEXT_SECONDARY, "--"
        else:
            color, style = (PALETTE[1] if i in highlight else PALETTE[0]), "-"
        box = FancyBboxPatch((i + 0.08, 0.22), 0.84, 0.56,
                             boxstyle="round,pad=0.02,rounding_size=0.06",
                             facecolor=color + "1f", edgecolor=color, linewidth=1.5, linestyle=style)
        ax.add_patch(box)
        # la letra se achica con textos largos para que no se salgan de la caja
        fs_name = 9 if len(name) <= 15 else 9 * 15 / len(name)
        fs_detail = 7.5 if len(detail) <= 22 else 7.5 * 22 / len(detail)
        ax.text(i + 0.5, 0.58, name, ha="center", va="center", fontsize=fs_name, fontweight="bold",
                color=TEXT_SECONDARY if i in outside else TEXT_PRIMARY)
        ax.text(i + 0.5, 0.38, detail, ha="center", va="center", fontsize=fs_detail, color=TEXT_SECONDARY)
        if i in outside:
            ax.text(i + 0.5, 0.1, "fuera del modelo", ha="center", va="center", fontsize=7,
                    style="italic", color=TEXT_SECONDARY)
        if i < n - 1:
            # flecha hacia el siguiente bloque (punteada si ese bloque está fuera del modelo)
            ax.annotate("", xy=(i + 1.08, 0.5), xytext=(i + 0.92, 0.5),
                        arrowprops=dict(arrowstyle="->", color=TEXT_SECONDARY, lw=1.2,
                                        linestyle="--" if (i + 1) in outside else "-"))
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig
