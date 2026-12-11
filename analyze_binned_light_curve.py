# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 10:46:03 2026

@author: Riley
"""

#edited from Anvith's lightcurve code

import csv
import numpy as np
import os
import matplotlib.pyplot as plt

results_folder = "results"          # folder holding target.csv, ref1.csv, ref2.csv, ref3.csv
plot_name     = "binned_lightcurve.png"
output_file     = "relative_flux1.csv"

def get_data(filename):
    with open(filename, "r") as file:
        rows = list(csv.DictReader(file))
        def col(key):
            return np.array([float(r[key]) if r[key] not in ("", "None") else np.nan 
                             for r in rows])
    return {"time": col("time"),"flux": col("flux"),"err": col("flux_err"),}

def bin_data(name):
    filename = os.path.join(results_folder, f"{name}.csv")
    data = get_data(filename)
    times = data["time"]
    fluxes = data["flux"]
    flux_errs = data["err"]
    times = times*60 #get times in minutes
    j = 0
    for n in range(len(times)):
        diff = times[n]-times[0]
        #check to see spacing on binning up to a fifth of a minute
        #assuming evenly spaced times
        if np.isclose(diff,10.0,atol = 0.2):
            j = n
            break
    binned_fluxes = np.zeros((int(len(times)/j)))
    binned_flux_errs = np.zeros((int(len(times)/j)))
    binned_times = np.zeros((int(len(times)/j)))
    l = 0
    for i in range(0,len(times)-j,j):
        sliced_fluxes = fluxes[i:i+n]
        sliced_times = times[i:i+n]
        sliced_flux_errs = flux_errs[i:i+n]
        binned_flux = np.median(sliced_fluxes)
        binned_fluxes[l] = binned_flux
        binned_flux_err = 1/j*np.sqrt(sum(err**2 for err in sliced_flux_errs))
        binned_flux_errs[l] = binned_flux_err
        binned_time = np.median(sliced_times)
        binned_times[l] = binned_time
        l+=1
    print(f"Cut off last {len(times)-i} data points")
    binned_times = binned_times/60 #puts time back in hours
    return {"time":binned_times,"flux":binned_fluxes,"err":binned_flux_errs}

        
def calc_radius(fluxes,flux_errs):
    baseline = []
    for flux in fluxes:
        if flux>=1.0:
            baseline.append(flux)
    depth = np.mean(np.array(baseline)) - np.min(fluxes)
    star_radius = 5.6351e8 #in m
    star_err = 9.0441e6
    depth_err = flux_errs[np.argmin(fluxes)]
    planet_radius = star_radius*np.sqrt(depth)
    planet_err = np.sqrt(depth*star_err**2+star_radius**2/4/depth*depth_err**2)
    p_r_jup = planet_radius/6.9911e7
    p_err_jup = planet_err/6.9911e7
    print(f"The planet's radius is {planet_radius} \u00b1 {planet_err} meters" 
          f" or {p_r_jup} \u00b1 {p_err_jup} Jupiter radii")
    
    


def ratio(num, num_err, den, den_err):
    r = num / den
    r_err = np.abs(r) * np.sqrt((num_err / num) ** 2 + (den_err / den) ** 2)
    return r, r_err


def main():
    tgt = bin_data("target")
    refs = [bin_data(f"ref{i}") for i in (1, 2, 3)]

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
    ax.set_title("Exoplanet Light Curve")
    axes[-1, 0].set_xlabel(xlabel)
    fig.tight_layout()
    fig.savefig(plot_name, dpi=150)
    print(f"Saved {plot_name} and {output_file}")
    
    calc_radius(rel[good], rel_err[good])

main()
            
    
    