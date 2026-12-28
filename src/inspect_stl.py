import re
import struct
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "data" / "raw" / "hpt.STL"
data = path.read_bytes()

vertices = []
triangle_count = None
file_format = "ASCII"

if len(data) >= 84:
    count = struct.unpack_from("<I", data, 80)[0]
    if 84 + 50 * count == len(data):
        file_format = "binary"
        triangle_count = count
        for i in range(count):
            start = 84 + 50 * i + 12
            vertices_in_triangle = struct.unpack_from("<9f", data, start)
            for j in range(0, 9, 3):
                vertices.append(vertices_in_triangle[j:j + 3])

if file_format == "ASCII":
    text = data.decode("utf-8", errors="ignore")
    matches = re.findall(
        r"\bvertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)",
        text,
        flags=re.IGNORECASE,
    )
    vertices = [tuple(map(float, item)) for item in matches]
    triangle_count = len(vertices) // 3

if not vertices:
    raise SystemExit("No STL vertices could be read.")

print("STL format:", file_format)
print("Triangles:", triangle_count)

for index, axis in enumerate(("x", "y", "z")):
    values = [point[index] for point in vertices]
    print(f"{axis}: min={min(values):.6f}, max={max(values):.6f}")