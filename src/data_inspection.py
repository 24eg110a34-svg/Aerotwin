from pathlib import Path

from docx import Document


def find_cfd_files(folder):
    result = {"tecplot": [], "meanvalue": [], "simulation": [], "convergence": [], "docx": []}
    for f in sorted(Path(folder).rglob("*")):
        if not f.is_file():
            continue
        ext = f.suffix.lower()
        if ext in [".plt", ".szplt"]:
            result["tecplot"].append(f)
        elif ext == ".meanvalue":
            result["meanvalue"].append(f)
        elif ext in [".inout", ".overall", ".rest", ".forces"]:
            result["simulation"].append(f)
        elif ext in [".png", ".jpg", ".jpeg"] and "converg" in f.name.lower():
            result["convergence"].append(f)
        elif ext == ".docx" and not f.name.startswith("~$"):
            result["docx"].append(f)
    return result


def preview(path, lines=10):
    with open(path, "rb") as handle:
        data = handle.read(3000)
    if b"\x00" in data:
        return "[binary file]"
    return "\n".join(data.decode("utf-8", errors="replace").splitlines()[:lines])


def read_docx(path):
    doc = Document(str(path))
    lines = []
    for p in doc.paragraphs:
        if p.text.strip():
            lines.append(p.text.strip())
    for number, table in enumerate(doc.tables, start=1):
        lines.append("--- Table " + str(number) + " ---")
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            lines.append(" | ".join(cells))
    return lines
