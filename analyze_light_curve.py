
"""
relative flux = target / (ref1 + ref2 + ref3), normalised to a median of 1

"""
import csv
import os

import numpy as np
import matplotlib.pyplot as plt


results_folder = "results2"          # folder holding target.csv, ref1.csv, ref2.csv, ref3.csv
plot_name     = "lightcurve2.png"
output_file     = "relative_flux1.csv"


def read_star(name):
    path = os.path.join(results_folder, f"{name}.csv")
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    def col(key):
        return np.array([float(r[key]) if r[key] not in ("", "None") else np.nan
                         for r in rows])
    return {"time": col("time"),"flux": col("flux"),"err": col("flux_err"),}


def ratio(num, num_err, den, den_err):
    r = num / den
    r_err = np.abs(r) * np.sqrt((num_err / num) ** 2 + (den_err / den) ** 2)
    return r, r_err


def main():
    tgt = read_star("target")
    refs = [read_star(f"ref{i}") for i in (1, 2, 3)]

    ref_flux = sum(r["flux"] for r in refs)
    ref_err = np.sqrt(sum(r["err"] ** 2 for r in refs))
    rel, rel_err = ratio(tgt["flux"], tgt["err"], ref_flux, ref_err)

    good = np.isfinite(rel) & np.isfinite(rel_err) & (ref_flux > 0) & (tgt["flux"] > 0)
    print(f"Using {good.sum()} of {len(rel)} frames")

    # Normalise to median = 1
    norm = np.median(rel[good])
    rel, rel_err = rel / norm, rel_err / norm

    t = tgt["time"]
    if np.isfinite(t[good]).all() and np.ptp(t[good]) > 0:
        x = t - t[good][0]
        #h0 = t[good][0] % 24
        xlabel = ("Hours since start")

    with open(output_file, "w") as fh:
        fh.write("x,time,relative_flux,relative_flux_err\n")
        for xi, ti, ri, ei, g in zip(x, t, rel, rel_err, good):
            if g:
                fh.write(f"{xi:.6f},{ti},{ri:.6f},{ei:.6f}\n")

    # Plot
    fig, axes = plt.subplots(1, 1, figsize=(10, 4.5), sharex=True,
                             squeeze=False)
    ax = axes[0, 0]
    ax.errorbar(x[good], rel[good], yerr=rel_err[good], fmt="o", ms=3,
                color="k", ecolor="0.6", elinewidth=0.8, capsize=0)
    ax.axhline(1.0, color="r", lw=0.8, ls="--")
    ax.set_ylabel("Target Relative Flux")
    ax.grid(alpha=0.3)
    ax.set_ylim([0.98, 1.015])
    axes[-1, 0].set_xlabel(xlabel)
    fig.tight_layout()
    fig.savefig(plot_name, dpi=150)
    print(f"Saved {plot_name} and {output_file}")

main()
