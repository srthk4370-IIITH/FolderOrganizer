from pathlib import Path
import torch
import torch.nn as nn

from slm.nn import LargeFileNet
from slm.train import NGRAM_DIM, encode_filename, vectorize_tfidf

import util

# Load ensemble once at import time
_CKPT_PATH = Path(__file__).resolve().parent.parent / "data" / "checkpoints" / "ensemble.pt"
_CKPT = torch.load(_CKPT_PATH, map_location="cpu", weights_only=True)

_LABELS = _CKPT["labels"]
_IDF = _CKPT["idf"]
_W_CNN = _CKPT["w_cnn"]

_CNN = LargeFileNet(vocab=50, classes=len(_LABELS))
_CNN.load_state_dict(_CKPT["large_state"])
_CNN.eval()

_LOGREG = nn.Linear(NGRAM_DIM, len(_LABELS))
_LOGREG.load_state_dict(_CKPT["logreg_state"])
_LOGREG.eval()


@torch.no_grad()
def classify_with_model(name: str, threshold: float = 0.35) -> tuple:
    ids = torch.tensor([encode_filename(name)], dtype=torch.long)
    tfidf = vectorize_tfidf([name], _IDF)

    p_cnn = torch.softmax(_CNN(ids), dim=1)[0]
    p_lr = torch.softmax(_LOGREG(tfidf), dim=1)[0]
    probs = _W_CNN * p_cnn + (1.0 - _W_CNN) * p_lr

    conf, idx = probs.max(dim=0)
    score = round(conf.item(), 4)
    return (_LABELS[idx.item()], score)

def classify(name: str) -> str:
    i = name.rfind('.')
    filename = name[:i]
    extension = name[i + 1 :].lower() if i != -1 else ""

    known_extension_installers = {
    "exe", "msi", "msix", "appx",
    "deb", "rpm", "AppImage", "dmg",
    "pkg", "apk", "snap", "flatpak"
    }

    if extension in known_extension_installers:
        return "Installers"

    known_code_extensions = {
    # C / C++
    "c", "h", "cpp", "cxx", "cc", "hpp", "hxx", "hh",

    # Java / JVM
    "java", "class", "kt", "kts", "scala", "groovy",

    # Python
    "py", "pyw", "pyi", "ipynb",

    # JavaScript / TypeScript
    "js", "jsx", "mjs", "cjs",
    "ts", "tsx", "mts", "cts",

    # Web
    "html", "htm", "css", "scss", "sass", "less",

    # Systems programming
    "rs", "go", "zig", "swift", "m", "mm",

    # .NET
    "cs", "fs", "fsx", "vb",

    # Scripting
    "php", "rb", "pl", "pm", "lua", "r",

    # Shell
    "sh", "bash", "zsh", "fish", "ps1", "bat", "cmd",

    # Functional
    "hs", "lhs", "ml", "mli", "clj", "cljs", "ex", "exs", "erl", "hrl",

    # Other languages
    "dart", "jl", "sol", "sql", "plsql",
    "vue", "svelte", "astro",
    }

    if extension in known_code_extensions:
        return "Code"
    
    (x, y) = classify_with_model(util.clean_name(name))
