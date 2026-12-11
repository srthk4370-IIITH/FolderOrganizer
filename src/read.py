import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import classify
import files
import move

LOG_NAME = ".organizer_log.json"
SKIP_EXACT = {"desktop.ini", "thumbs.db", LOG_NAME}
SKIP_EXTS = {".crdownload", ".part", ".tmp"}


def should_skip(path: Path) -> bool:
    """Skip hidden files, partial downloads, system files, and the undo log."""
    name = path.name
    if name.startswith(".") or name.lower() in SKIP_EXACT:
        return True
    if path.suffix.lower() in SKIP_EXTS:
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Organize Downloads folder safely.")
    parser.add_argument("--dir", type=Path, default=Path.home() / "Downloads", help="Target folder")
    parser.add_argument("--apply", action="store_true", help="Actually move files (default: preview only)")
    parser.add_argument("--undo", action="store_true", help="Reverse the last --apply run")
    args = parser.parse_args()

    folder = args.dir.resolve()
    log_path = folder / LOG_NAME

    if args.undo:
        if not log_path.exists():
            print("No undo log found.")
            return
        moves = json.loads(log_path.read_text(encoding="utf-8"))
        for src_str, dst_str in reversed(moves):
            src, dst = Path(src_str), Path(dst_str)
            if dst.exists():
                move.move(dst, src.name, src.parent)
        log_path.unlink()
        print(f"Undid {len(moves)} move(s).")
        return

    size_groups: dict[int, list[str]] = defaultdict(list)
    for item in folder.iterdir():
        if item.is_file() and not should_skip(item):
            size_groups[item.stat().st_size].append(str(item))

    uni, dup = files.hash(size_groups)

    plan: list[tuple[Path, str, Path]] = []
    for file_path in uni:
        src = Path(file_path)
        dest_rel = classify.classify(src.name)
        plan.append((src, src.name, folder / dest_rel))

    for file_path in dup:
        src = Path(file_path)
        plan.append((src, src.name, folder / "Duplicates"))

    if not plan:
        print(f"Nothing to organize in {folder}.")
        return

    print(f"Planned moves ({len(plan)} file(s)):")
    for src, name, dest_dir in plan:
        print(f"  {name}  ->  {dest_dir.relative_to(folder)}/{name}")

    if not args.apply:
        print("\nPreview only. Re-run with --apply to move files.")
        return

    executed: list[list[str]] = []
    for src, name, dest_dir in plan:
        final_dst = move.move(src, name, dest_dir)
        executed.append([str(src), str(final_dst)])

    log_path.write_text(json.dumps(executed, indent=2), encoding="utf-8")
    print(f"\nMoved {len(executed)} file(s). Log saved to {log_path}")


if __name__ == "__main__":
    main()
