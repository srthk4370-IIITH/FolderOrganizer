from pathlib import Path

folder = Path.home() / "Downloads"
d_path = str(folder)
files = []

for items in folder.iterdir():
    if items.is_file():
        files.append(str(items)[len(d_path)+1:])


