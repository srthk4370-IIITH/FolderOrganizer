import re

def clean_name(filename: str) -> str:
    parts = filename.rsplit(".", 1)

    name = parts[0]
    extension = f".{parts[1].lower()}" if len(parts) > 1 else ""

    patterns = [
        r"\s*\(\d+\)$",
        r"\s*-\s*copy(?:\s*\(\d+\))?$",
        r"\s*_copy(?:\s*\(\d+\))?$",
        r"\s+copy(?:\s*\(\d+\))?$",
    ]

    name = name.lower().strip()

    changed = True
    while changed:
        changed = False
        for pattern in patterns:
            updated = re.sub(pattern, "", name, flags=re.IGNORECASE).strip()
            if updated != name:
                name = updated
                changed = True

    return name + extension