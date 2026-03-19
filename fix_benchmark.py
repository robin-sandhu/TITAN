import re
from pathlib import Path

# Path to the source and target files
src = Path("/Users/Robbie/Downloads/benchmark_v10_final.py")
tgt = Path("/Users/Robbie/robin_useful/gemini/antigravity/scratch/TITAN/benchmarks/benchmark_final_rigorous.py")

with open(src, "r") as f:
    text = f.read()

# Make sure it only has the 22 clinical datasets and none of the 8. 
# We'll just remove lines containing the 8 datasets (they are mostly commented out already, but we want to physically delete the lines).
datasets_to_remove = ["Yeast", "Car_Evaluation", "Digits", "Steel_Plates", "Segment", "Spambase", "Waveform", "Optdigits"]

new_lines = []
for line in text.splitlines():
    if any(ds in line for ds in datasets_to_remove):
        continue
    new_lines.append(line)

new_text = "\n".join(new_lines) + "\n"

with open(tgt, "w") as f:
    f.write(new_text)

print("Target replaced with source, removing the 8 datasets.")
