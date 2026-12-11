import re
from pathlib import Path
import torch
import torch.nn as nn

from slm.nn import LargeFileNet
from slm.train import NGRAM_DIM, encode_filename, vectorize_tfidf

from src import util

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

def classify(name) -> str:
    i = name.rfind(".")
    extension = name[i + 1 :].lower() if i != -1 else ""

    known_extension_installers = {
        "exe", "msi", "msix", "appx",
        "deb", "rpm", "appimage", "dmg",
        "pkg", "apk", "snap", "flatpak",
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
    
    cleaned = util.clean_name(name)
    (x, y) = classify_with_model(cleaned)
    if y >= 0.6 and x != "Misc/":
        return x[:-1]
    else:
        low = cleaned.lower()
        # Tokenize on non-alphanumeric chars for exact short-word matching (e.g. "os", "dp", "cv")
        tokens = set(re.split(r"[^a-z0-9]+", low))

        # 1. Keyword fallback rules (ordered from most specific to general)
        keyword_rules: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
            # (Label, substring matches, exact token matches)
            ("Resumes", ("resume", "curriculum_vitae", "curriculum vitae", "cover_letter", "cover letter"), ("cv",)),
            ("Invoices", ("invoice", "receipt", "billing", "payment", "gst", "tax_inv", "bill_"), ("inv", "bill")),
            ("Certificates", ("certif", "boarding_pass", "boarding pass", "e-ticket", "e_ticket", "ticket", "transcript", "diploma", "passport", "license"), ("id",)),
            ("Screenshots", ("screenshot", "screen_shot", "screen shot", "captura", "bildschirmfoto", "snip"), ()),
            ("Installers", ("setup", "installer", "install_", "whql", "driver", "software", "sdk", "runtime", "repack", "portable"), ("x64", "arm64", "win64", "win10", "win11")),
            ("Reports", ("repor", "postmortem", "audit", "evaluation", "summary", "retrospective", "quarterly", "annual", "benchmark", "findings", "release_notes", "releasenotes"), ("prd", "q1", "q2", "q3", "q4")),
            ("Acads", (
                "acad", "lecture", "assignment", "assign", "tutorial", "syllabus", "midsem", "endsem",
                "midterm", "exam", "quiz", "problem_set", "practice", "questions", "solutions",
                "thesis", "dissertation", "arxiv", "ieee", "neurips", "icml", "iclr", "cvpr",
                "course_project", "phase1", "phase2", "phase3", "phase4", "phase_1", "phase_2",
                "algorithm", "calculus", "algebra", "physics", "chemistry", "thermo", "mechanics",
                "relativity", "database", "dbms", "networks", "operating_system", "compiler",
                "huffman", "kruskal", "matching", "max_flow", "randhash", "hashing", "probab",
                "machine_learning", "deep_learning", "seating", "booklet",
            ), (
                "lec", "hw", "tut", "lab", "sol", "key", "qns", "os", "dp", "dsu", "aad", "pns",
                "cs", "ma", "ee", "ec", "ph", "ch", "bio", "stat", "ml", "ai", "nlp",
                "l16", "m1", "ga2", "ia2",
            )),
            ("Books", ("ebook", "textbook", "handbook", "edition", "oreilly", "springer", "pearson", "mit_press", "chapter"), ("book", "vol")),
            ("Notes", ("notes", "cheatsheet", "cheat_sheet", "revision", "scratchpad", "journal", "checklist", "highlights"), ("note",)),
            ("Datasets", ("dataset", "kaggle", "benchmark", "ohlcv", "clickstream", "readings", "stats", "rankings", "metrics", "scores"), ("csv", "json", "parquet", "jsonl")),
            ("Movies", ("1080p", "720p", "2160p", "bluray", "webrip", "web-dl", "x264", "x265", "hevc", "hdr10", "directors_cut", "dual_audio", "trailer"), ("4k",)),
            ("Songs", ("320kbps", "lossless", "official_audio", "official audio", "acoustic", "remix", "instrumental", "remastered", "podcast", "lyrics"), ("flac", "mp3")),
        ]

        for label, substrings, exact_tokens in keyword_rules:
            if any(sub in low for sub in substrings) or (tokens & set(exact_tokens)):
                return label

        # 2. Nothing matched confidently -> Misc/<Subfolder> based on extension
        image_exts = {"png", "jpg", "jpeg", "webp", "gif", "bmp", "svg", "ico", "heic", "tiff"}
        video_exts = {"mp4", "mkv", "avi", "mov", "webm", "flv", "wmv", "m4v"}
        text_exts = {"txt", "md", "rtf", "doc", "docx", "odt", "log", "json", "xml", "yaml", "yml", "csv"}

        if extension in image_exts:
            return "Misc/Images"
        if extension in video_exts:
            return "Misc/Videos"
        if extension == "pdf":
            return "Misc/PDFs"
        if extension in text_exts:
            return "Misc/Text"
        return "Misc/Random"