# Continuous Data Graph

import re
import ast
import numpy as np
import matplotlib.pyplot as plt

# Read the Markdown file containing arr1 to arr218
with open("T2_data.md", "r", encoding="utf-8") as file:
    content = file.read()

# Extract all arrays automatically
pattern = r"arr(\d+)\s*=\s*(\[[\s\S]*?\])"
matches = re.findall(pattern, content)

# Sort arrays by serial number
matches.sort(key=lambda item: int(item[0]))

# Create one graph
plt.figure(figsize=(16, 8))

cmap = plt.cm.turbo
total = len(matches)

for i, (serial, values) in enumerate(matches):
    arr = ast.literal_eval(values)

    cycles = np.arange(1, len(arr) + 1)
    color = cmap(i / max(total - 1, 1))

    plt.plot(
        cycles,
        arr,
        color=color,
        linewidth=0.7,
        alpha=0.65
    )

plt.title(f"T2 Temperature (°R) vs Cycle - {total} Serials")
plt.xlabel("Cycle number")
plt.ylabel("Temperature (°R)")

plt.grid(True, alpha=0.25)

# Color bar identifies each serial
sm = plt.cm.ScalarMappable(
    cmap=cmap,
    norm=plt.Normalize(vmin=1, vmax=total)
)
sm.set_array([])

cbar = plt.colorbar(sm, ax=plt.gca())
cbar.set_label("Serial number (arr1 → arr218)")

plt.tight_layout()
plt.savefig("T2_temperature_graph.png", dpi=300)
plt.show()
