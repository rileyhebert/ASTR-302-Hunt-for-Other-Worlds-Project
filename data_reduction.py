import glob
import os

import numpy as np
from astropy.io import fits
from astropy.stats import SigmaClip, sigma_clipped_stats
from photutils.aperture import (CircularAperture, CircularAnnulus,
                                aperture_photometry, ApertureStats)
from photutils.centroids import centroid_com
from photutils.segmentation import detect_sources
from scipy.ndimage import gaussian_filter, binary_dilation


folder      = r"C:\Users\anvit\Downloads\College\Fall 2026\ASTR 302\Project\wasp2.raw"          # folder with the 400 FITS files
bias_file = "median_bias.fits"
flat_file = "median_flat.fits"
outdir      = "results2"

# Star positions on the 24th fits file
stars = {
    "target": (949.939, 1157.58),
    "ref1":   (763.315, 1779.66),
    "ref2":   (1078.5, 1638.65),
    "ref3":   (1493.22, 1111.96),
}


# Correcting images, getting time from fits files
def parse_time_obs(value):
    if value is None:
        return np.nan
    try:
        parts = str(value).strip().split("T")[-1].split(":")
        h, m = float(parts[0]), float(parts[1])
        s = float(parts[2]) if len(parts) > 2 else 0.0
        if len(parts) > 3:                 # fourth field = milliseconds
            s += float(parts[3]) / 1000.0
        return h + m / 60.0 + s / 3600.0
    except (ValueError, IndexError):
        return np.nan


def norm_flat(flat_file, bias_file):
    raw_flat = fits.getdata(flat_file).astype(np.float64)   # float: avoid unsigned-int wraparound
    bias = fits.getdata(bias_file).astype(np.float64)
    normed_flats = (raw_flat - bias) / np.median(raw_flat - bias)
    return normed_flats


def correct_data(data_file, normed_flat):
    raw_image = fits.getdata(data_file).astype(np.float64)
    corrected_image = raw_image / normed_flat
    return corrected_image


# Masking of neighbouring stars; Boolean mask covering every detected star other than our target and refs
def make_star_mask(image, own_positions):
    img = np.nan_to_num(image, nan=np.nanmedian(image))
    sm = gaussian_filter(img, 3.0)                      # smoothing sigma (px) before detection
    mean, med, std = sigma_clipped_stats(sm, sigma=3.0)
    threshold = med + 3.0 * std                         # detection threshold: 3 sigma above sky
    try:
        # 50 = minimum number of connected pixels for a detection
        seg = detect_sources(sm, threshold=threshold, n_pixels=50)    # photutils >= 3.0
    except TypeError:
        seg = detect_sources(sm, threshold=threshold, npixels=50)     # older photutils
    if seg is None:
        return np.zeros(image.shape, dtype=bool)

    labels = seg.data.copy()
    ny, nx = labels.shape
    for (x, y) in own_positions:
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < nx and 0 <= yi < ny and labels[yi, xi] > 0:
            labels[labels == labels[yi, xi]] = 0

    mask = labels > 0
    r = 6                                               # grow each masked star by 6 px
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    mask = binary_dilation(mask, structure=(xx * xx + yy * yy <= r * r))
    return mask


# Centroiding (neighbour pixels masked out)
def refine_centroid(image, x0, y0, star_mask=None):
    box = 40                                           # centroid cutout half-width (px)
    ny, nx = image.shape
    xi, yi = int(round(x0)), int(round(y0))
    xlo, xhi = max(xi - box, 0), min(xi + box + 1, nx)
    ylo, yhi = max(yi - box, 0), min(yi + box + 1, ny)
    cut = image[ylo:yhi, xlo:xhi].copy()
    bad = ~np.isfinite(cut)
    if star_mask is not None:
        bad |= star_mask[ylo:yhi, xlo:xhi]

    good = cut[~bad]
    if good.size == 0:
        return x0, y0
    cut[bad] = np.median(good)
    cut -= np.median(good)          # remove sky pedestal
    cut[cut < 0] = 0
    cut[bad] = 0                    # neighbours contribute nothing

    cx, cy = centroid_com(cut)
    if not (np.isfinite(cx) and np.isfinite(cy)):
        return x0, y0
    return cx + xlo, cy + ylo



def curve_of_growth(image, positions, star_mask, outdir):
    extraction_r = np.arange(2, 39, 1.0)   
    nan_mask = ~np.isfinite(image)
    bad_mask = nan_mask | star_mask       
    curves, recs = {}, {}
    for name, (x, y) in positions.items():
        x, y = refine_centroid(image, x, y, star_mask)

        annulus = CircularAnnulus((x, y), 40.0, 55.0)
        bkg_stats = ApertureStats(image, annulus, mask=bad_mask,
                                  sigma_clip=SigmaClip(sigma=3.0, maxiters=5))
        sky = float(bkg_stats.median)
        good = aperture_photometry((~bad_mask).astype(float), annulus, method="center")
        if good["aperture_sum"][0] < 10:   # too few sky pixels to trust
            sky = np.nan

        flux_values = []
        for r in extraction_r:
            aperture = CircularAperture((x, y), r=r)
            phot_table = aperture_photometry(image, aperture, mask=nan_mask)
            flux_values.append(float(phot_table["aperture_sum"][0]) - sky * aperture.area)
        flux_values = np.array(flux_values)
        curves[name] = flux_values

        plateau = np.median(flux_values[-3:])
        idx = np.where(flux_values >= 0.99 * plateau)[0]
        recs[name] = float(extraction_r[idx[0]]) if len(idx) else float(extraction_r[-1])
        
    return max(recs.values())



def photometry(image, x, y, r_ap, r_in, r_out, gain, read_noise, star_mask):
    nan_mask = ~np.isfinite(image)
    bad_mask = nan_mask | star_mask        

    aperture = CircularAperture((x, y), r=r_ap)
    annulus = CircularAnnulus((x, y), r_in, r_out)

    bkg_stats = ApertureStats(image, annulus, mask=bad_mask,
                              sigma_clip=SigmaClip(sigma=3.0, maxiters=5))
    sky = float(bkg_stats.median)
    good = aperture_photometry((~bad_mask).astype(float), annulus, method="center")
    n_sky = float(good["aperture_sum"][0])  # number of good sky pixels
    if n_sky < 10:                          
        sky = np.nan

    phot_table = aperture_photometry(image, aperture, mask=nan_mask)
    n_pix = aperture.area
    flux_adu = float(phot_table["aperture_sum"][0]) - sky * n_pix

    # contamination check: masked-star pixels inside the aperture
    contam = aperture_photometry(star_mask.astype(float), aperture, method="center")
    c = float(contam["aperture_sum"][0])    # NaN if the aperture is completely off the image
    n_contam = int(round(c)) if np.isfinite(c) else -1

    # CCD equation
    star_e = max(flux_adu, 0.0) * gain
    factor = 1.0 + n_pix / max(n_sky, 1)
    sky_e = max(sky, 0.0) * gain * n_pix * factor
    rn_e = n_pix * factor * read_noise ** 2
    err = np.sqrt(star_e + sky_e + rn_e)
    flux = flux_adu * gain
    snr = flux / err if err > 0 else np.nan
    return flux, err, snr, n_contam



def main():


    files = sorted(glob.glob(os.path.join(folder, "*.fit*")))
    print(f"Found {len(files)} files; skipping the first 23")
    files = files[23:]          # skip the first 23 files (sorted by name); start at the 24th
    print(f"Processing {len(files)} science frames, starting with {os.path.basename(files[0])}")

    normed_flat = norm_flat(flat_file, bias_file)
    os.makedirs(outdir, exist_ok=True)

    positions = dict(stars)     # copy: positions get updated as the stars are tracked
    names = list(positions.keys())

    # first frame
    img0 = correct_data(files[0], normed_flat)
    mask0 = make_star_mask(img0, list(positions.values()))
    rec = curve_of_growth(img0, positions, mask0, outdir)
    print(f"  suggested aperture radius: {rec:.1f} px (default is 32)")
    r_ap = rec # aperture radius (px)
    if r_ap >= 40.0:                               
        print(f"  WARNING: aperture {r_ap} >= annulus inner radius 40; "
              "increase the annulus radii")

    # all frames 
    results = {n: [] for n in names}
    prev_t, day_offset = None, 0.0      # for handling observations that cross midnight
    for i, f in enumerate(files):
        try:
            img = correct_data(f, normed_flat)
            hdr = fits.getheader(f)
        except Exception as e:
            print(f"  [skip] {f}: {e}")
            continue
        gain = float(hdr.get("GAIN"))        # e-/ADU from the header
        rn = float(hdr.get("RDNOISE"))       # read noise in e- from the header

        t = parse_time_obs(hdr.get("TIME-OBS"))
        if np.isfinite(t):
            if prev_t is not None and (t + day_offset) < prev_t - 12.0:
                day_offset += 24.0      # clock wrapped past midnight
            t += day_offset
            prev_t = t

        # neighbour mask for current file
        star_mask = make_star_mask(img, list(positions.values()))

        for n in names:
            x0, y0 = positions[n]
            x, y = refine_centroid(img, x0, y0, star_mask)
            positions[n] = (x, y)           # tracking
            flux, err, snr, nc = photometry(img, x, y, r_ap, 40.0, 55.0, gain, rn,
                                              star_mask)
            results[n].append((i, os.path.basename(f), t, x, y, flux, err, snr, nc))

        if (i + 1) % 25 == 0 or i == len(files) - 1:
            print(f"  processed {i + 1}/{len(files)}")

    header = "time,flux,flux_err,snr"
    for n in names:
        out = os.path.join(outdir, f"{n}.csv")
        with open(out, "w") as fh:
            fh.write(header + "\n")
            for r in results[n]:
                fh.write(f"{r[2]},{r[5]:.4f},{r[6]:.4f},{r[7]:.3f}\n")
        print(f"Wrote {out}")



main()
