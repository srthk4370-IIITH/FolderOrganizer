from pathlib import Path
import files

folder = Path.home() / "Downloads"
d_path = str(folder)
files: dict[int, list[str]] = {}

for items in folder.iterdir():
    if items.is_file():
        files[items.stat().st_size].append(str(items))
    
uni, dup = hash(files)




