from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Folder containing all four CSV files
folder = Path("/Users/caseygaiddon/Documents/Python/ASTR302/Final Project/results2")
folder2 = Path("/Users/caseygaiddon/Documents/Python/ASTR302/Final Project")

files = {
    "Target star": "target.csv",
    "Reference star 1": "ref1.csv",
    "Reference star 2": "ref2.csv",
    "Reference star 3": "ref3.csv",
}

plt.figure(figsize=(10, 6))

for star_name, filename in files.items():
    df = pd.read_csv(folder / filename)
    plt.plot(df["time"] - 3, df["snr"], marker=".", linestyle="-",
         label=star_name)

plt.xlabel("Time")
plt.ylabel("SNR")
plt.title("SNR vs. Time")
plt.legend()
plt.grid(True)
plt.tight_layout()

output_file = folder2 / "snr_vs_time.png"
plt.savefig(output_file, dpi=300, bbox_inches="tight")
plt.show()
