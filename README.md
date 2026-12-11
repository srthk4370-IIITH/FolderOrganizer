# Downloads Folder Organizer

An in-place **Downloads** folder organizer that deduplicates files by content (SHA-256) and classifies them into structured folders using deterministic rules, a PyTorch character-level ensemble (`LargeFileNet` + Char N-Gram Logistic Regression), and keyword fallbacks.

---

## Folder Layout

Files are organized inside your target folder (`~/Downloads` by default):

```text
Downloads/
├── Acads/          (papers, lectures, assignments, exams, theses, labs)
├── Books/          (ebooks, textbooks, handbooks)
├── Notes/          (personal/meeting/reading notes, cheatsheets)
├── Reports/        (PRDs, audits, evaluations, summaries)
├── Invoices/       (bills, receipts, payment confirmations)
├── Resumes/        (CVs, resumes, cover letters)
├── Certificates/   (certificates, IDs, boarding passes, tickets)
├── Datasets/       (CSV, JSON, Parquet, tabular data)
├── Code/           (source files, scripts, stylesheets)
├── Installers/     (exe, msi, dmg, deb, apk, setup packages)
├── Movies/         (films, TV episodes, video releases)
├── Songs/          (music, podcasts, audio tracks)
├── Screenshots/    (OS screenshots and snips)
├── Misc/           (fallback when rules and model are both unsure)
│   ├── Images/
│   ├── Videos/
│   ├── PDFs/
│   ├── Text/
│   └── Random/
└── Duplicates/     (extra byte-identical copies)
```

---

## Project Structure

```text
├── pyproject.toml           # Python >=3.12 + PyTorch (cu130)
├── scripts/
│   └── make_data.py         # Seeded synthetic dataset generator (14,500 rows)
├── slm/
│   ├── nn.py                # SmallFileNet (14k params) & LargeFileNet (1M params)
│   └── train.py             # Trains CNNs + CharNGramLogReg + Ensemble on CUDA
├── src/
│   ├── read.py              # CLI: scan, preview, --apply, --undo
│   ├── classify.py          # Hybrid rules -> Ensemble -> keyword fallback -> Misc/*
│   ├── files.py             # Size grouping + chunked SHA-256 duplicate detection
│   ├── move.py              # Non-overwriting moves (auto-renames name clashes)
│   └── util.py              # Filename normalization before model inference
└── data/                    # Gitignored: train.csv, val.csv, real.csv, checkpoints/
```

---

## Setup

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/).

```powershell
uv sync
```

---

## How to Run

### 1. Run the Organizer (Preview -> Dummy Test -> Real Downloads)

Because `src/` imports `slm/` from the project root, set `PYTHONPATH=.` when running from the repository root:

```powershell
$env:PYTHONPATH = '.'

# Always test on a dummy folder first!
uv run src/read.py --dir path\to\dummy_folder          # 1. Preview (moves nothing)
uv run src/read.py --dir path\to\dummy_folder --apply  # 2. Move files + write undo log
uv run src/read.py --dir path\to\dummy_folder --undo   # 3. Restore original layout

# When ready for your real Downloads folder:
uv run src/read.py                                     # Preview ~/Downloads
uv run src/read.py --apply                             # Apply moves to ~/Downloads
uv run src/read.py --undo                              # Undo last --apply if needed
```

### 2. Regenerate Data & Retrain the Models (Optional)

If you want to regenerate `data/train.csv` and `data/val.csv` and retrain the checkpoints in `data/checkpoints/`:

```powershell
$env:PYTHONPATH = '.'
uv run scripts/make_data.py --seed 42
uv run -m slm.train
```

---

## How Classification Works

1. **Unambiguous extensions** (`.exe`, `.msi`, `.py`, `.c`, `.jsx`, `.css`, `.sql`, etc.) are routed immediately to `Installers` or `Code`.
2. **Ensemble SLM** (`LargeFileNet` 1D CNN with `w_cnn=0.6` + `CharNGramLogReg` TF-IDF with `w=0.4`, stored in `data/checkpoints/ensemble.pt`) classifies cleaned filenames. Predictions with confidence `>= 0.60` (and not `Misc/`) are accepted directly.
3. **Keyword fallback** inspects filenames below `0.60` confidence for clear domain cues (academic subjects/course codes, `report`/`prd`/`audit`, `invoice`, `resume`, `setup`/`software`, etc.).
4. **Safe `Misc/` fallback** routes anything still ambiguous into `Misc/Images`, `Misc/Videos`, `Misc/PDFs`, `Misc/Text`, or `Misc/Random` by extension.

### Latest Model Benchmarks (CUDA, 14,500 synthetic rows, 510 real filenames)

| Model | `val.csv` | `real_clean` @ `0.00` | `real_all` @ `0.00` | `real_all` @ `0.35` |
| :--- | ---: | ---: | ---: | ---: |
| `SmallFileNet` | 95.81% | 72.25% | 81.96% | 81.76% |
| `LargeFileNet` | 98.12% | 75.72% | 85.69% | 86.86% |
| `CharNGramLogReg` | **98.59%** | 72.83% | 83.33% | 81.18% |
| `Ensemble` (`w_cnn=0.6`) | 98.47% | **77.46%** | **87.25%** | **89.02%** |

---

## Safety Rules & Known Pitfalls

- **Always preview first**: Never run `--apply` without reading the preview plan and backing up `Downloads` first.
- **Hidden & partial files are skipped**: Files starting with `.`, `desktop.ini`, `thumbs.db`, `.crdownload`, `.part`, `.tmp`, and `.organizer_log.json` are ignored.
- **No overwrites**: If a destination file with the same name already exists, `move.py` renames the incoming file to `stem (1).ext`, `stem (2).ext`, etc.
- **Pitfall — `PYTHONPATH` required**: Running `uv run src/read.py` without `$env:PYTHONPATH='.'` will raise `ModuleNotFoundError: No module named 'slm'` because Python puts `src/` on `sys.path` instead of the repo root.
- **Pitfall — Top-level files only**: `src/read.py` currently scans only top-level files in `--dir` (`folder.iterdir()`). Existing subfolders are left untouched, and duplicates already inside subfolders are not compared against top-level files.
- **Pitfall — Arbitrary duplicate keeper order**: `src/files.py` groups identical SHA-256 hashes in a `set`, so the file kept vs. moved to `Duplicates/` depends on set order rather than sorting by cleanest name or oldest timestamp.
- **Pitfall — Single-run undo log**: `.organizer_log.json` is overwritten on each `--apply`, so `--undo` only reverses the most recent `--apply` run.
- **Pitfall — Opaque short filenames**: Names without semantic cues (e.g., `18.pdf`, `scan0001.pdf`) cannot be classified reliably by filename alone and are intentionally routed to `Misc/`.
