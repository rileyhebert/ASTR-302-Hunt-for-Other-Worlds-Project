from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Folder containing the four CSV files.
# Change this if your files are stored somewhere else.
DATA_DIR = Path(
    "/Users/caseygaiddon/Documents/Python/ASTR302/Final Project/archive"
)

TARGET_FILE = DATA_DIR / "reduced_flux_file_T_N.csv"
REFERENCE_FILES = [
    DATA_DIR / "reduced_flux_file_R1_N.csv",
    DATA_DIR / "reduced_flux_file_R2_N.csv",
    DATA_DIR / "reduced_flux_file_R3_N.csv",
]
OUTPUT_FILE = DATA_DIR / "combined_flux_results.csv"

# Set to None to disable the minimum-flux filter.
MINIMUM_TARGET_FLUX = 5e5


def read_flux_file(filename):
    """Read a CSV and check that its flux columns contain numeric values."""
    if not filename.is_file():
        raise FileNotFoundError(
            f"Could not find:\n{filename}\n\n"
            "Check DATA_DIR and make sure the filename matches exactly."
        )

    data = pd.read_csv(filename, skipinitialspace=True)
    required = {"Flux", "Flux Error"}
    missing = required - set(data.columns)

    if missing:
        raise ValueError(f"{filename.name} is missing columns: {sorted(missing)}")

    columns = ["Flux", "Flux Error"]
    if "SNR" in data.columns:
        columns.append("SNR")

    for column in columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data[columns].isna().any().any():
        raise ValueError(f"{filename.name} has missing or non-numeric values.")

    if (data["Flux Error"] < 0).any():
        raise ValueError(f"{filename.name} contains negative flux errors.")

    return data


def plot_flux_and_snr(data, minimum_flux=5e5):
    """Plot target flux and SNR for measurements above the flux cutoff."""
    if "SNR" not in data.columns:
        print("Skipping Flux/SNR plot: the target file has no SNR column.")
        return

    flux = data["Flux"].to_numpy(dtype=float)
    flux_error = data["Flux Error"].to_numpy(dtype=float)
    snr = data["SNR"].to_numpy(dtype=float)

    valid = (
        np.isfinite(flux)
        & np.isfinite(flux_error)
        & np.isfinite(snr)
        & (flux_error >= 0)
        & (flux >= minimum_flux)
    )
    images = np.arange(len(data))[valid]

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    axes[0].errorbar(
        images, flux[valid], yerr=flux_error[valid],
        fmt="o", markersize=4, capsize=3,
    )
    axes[0].set_ylabel("Flux (counts)")
    axes[0].set_title("Flux of the Star Over Time")
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(images, snr[valid], s=20)
    axes[1].set_xlabel("Image Number")
    axes[1].set_ylabel("SNR")
    axes[1].set_title("Signal-to-Noise Ratio")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()


def ratio_and_error(numerator, numerator_error, denominator, denominator_error):
    """Calculate a ratio and its propagated uncertainty."""
    ratio = np.full_like(numerator, np.nan, dtype=float)
    error = np.full_like(numerator, np.nan, dtype=float)

    valid = (
        np.isfinite(numerator)
        & np.isfinite(numerator_error)
        & np.isfinite(denominator)
        & np.isfinite(denominator_error)
        & (numerator > 0)
        & (denominator > 0)
    )

    ratio[valid] = numerator[valid] / denominator[valid]
    error[valid] = ratio[valid] * np.hypot(
        numerator_error[valid] / numerator[valid],
        denominator_error[valid] / denominator[valid],
    )
    return ratio, error


def main():
    target = read_flux_file(TARGET_FILE)
    references = [read_flux_file(filename) for filename in REFERENCE_FILES]

    lengths = [len(target), *(len(reference) for reference in references)]
    if len(set(lengths)) != 1:
        raise ValueError(f"Input files have different row counts: {lengths}")

    # Plot target flux and SNR when the target CSV contains an SNR column.
    plot_flux_and_snr(target, minimum_flux=MINIMUM_TARGET_FLUX)

    target_flux = target["Flux"].to_numpy(dtype=float)
    target_error = target["Flux Error"].to_numpy(dtype=float)

    reference_fluxes = np.stack([
        reference["Flux"].to_numpy(dtype=float) for reference in references
    ])
    reference_errors = np.stack([
        reference["Flux Error"].to_numpy(dtype=float) for reference in references
    ])

    # Mean reference-star flux and uncertainty in that mean.
    mean_reference_flux = reference_fluxes.mean(axis=0)
    mean_reference_error = (
        np.sqrt(np.sum(reference_errors**2, axis=0)) / len(references)
    )

    mean_reference_snr = np.divide(
        mean_reference_flux,
        mean_reference_error,
        out=np.full_like(mean_reference_flux, np.nan),
        where=mean_reference_error != 0,
    )

    # Target/reference and reference/target flux ratios.
    relative_flux, relative_flux_error = ratio_and_error(
        target_flux,
        target_error,
        mean_reference_flux,
        mean_reference_error,
    )
    inverse_flux, inverse_flux_error = ratio_and_error(
        mean_reference_flux,
        mean_reference_error,
        target_flux,
        target_error,
    )

    # Choose valid measurements and normalize the inverse ratio to its median.
    good = (
        np.isfinite(inverse_flux)
        & np.isfinite(inverse_flux_error)
        & (target_flux > 0)
        & (mean_reference_flux > 0)
    )
    if MINIMUM_TARGET_FLUX is not None:
        good &= target_flux >= MINIMUM_TARGET_FLUX

    if not good.any():
        raise ValueError("No valid measurements remain after filtering.")

    baseline = np.median(inverse_flux[good])
    normalized_inverse = inverse_flux / baseline
    normalized_inverse_error = inverse_flux_error / baseline

    # Save the combined measurements and calculated ratios.
    output = pd.DataFrame({
        "Image Number": np.arange(len(target)),
        "Target Flux": target_flux,
        "Target Flux Error": target_error,
        "Mean Reference Flux": mean_reference_flux,
        "Mean Reference Flux Error": mean_reference_error,
        "Mean Reference SNR": mean_reference_snr,
        "Relative Flux": relative_flux,
        "Relative Flux Error": relative_flux_error,
        "Normalized Reference/Target": normalized_inverse,
        "Normalized Reference/Target Error": normalized_inverse_error,
    })
    output.to_csv(OUTPUT_FILE, index=False)
    print(output.head())
    print(f"\nSaved results to {OUTPUT_FILE}")

    # Inverse differential light curve, centered on the normalized baseline.
    images = np.arange(len(target_flux))

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.errorbar(
        images[good],
        normalized_inverse[good],
        yerr=normalized_inverse_error[good],
        fmt="o",
        markersize=3,
        capsize=2,
        alpha=0.7,
    )
    ax.axhline(
        1.0,
        color="black",
        linestyle="--",
        label="Normalized baseline",
    )
    ax.set_xlabel("Image Number")
    ax.set_ylabel("Mean Reference Flux / Target Flux")
    ax.set_title("Inverse Differential Light Curve")
    ax.set_ylim(0.92, 1.08)
    ax.set_xlim(0, 400)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    plt.show()


main()
