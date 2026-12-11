import shutil
from pathlib import Path


def move(source, file, dest) -> Path:
    """Move source into dest/file, renaming if a file with that name already exists."""
    source = Path(source)
    dest_folder = Path(dest)
    dest_folder.mkdir(parents=True, exist_ok=True)

    target = dest_folder / file
    if target.exists():
        stem = target.stem
        suffix = target.suffix
        i = 1
        while (dest_folder / f"{stem} ({i}){suffix}").exists():
            i += 1
        target = dest_folder / f"{stem} ({i}){suffix}"

    shutil.move(str(source), str(target))
    return target
