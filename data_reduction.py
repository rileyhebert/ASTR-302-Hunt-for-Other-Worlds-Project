import sys
import csv
import glob
import os

import numpy as np
from astropy.io import fits
from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry, ApertureStats
from photutils.centroids import centroid_sources, centroid_com
from scipy.ndimage import median_filter, gaussian_filter


# Stars that get masked out near the target star
mask_stars = [ (939.234, 1340.63), (950.955, 1206.95),]


# wasp2.0009.fits to wasp2.0023.fits are not used
skip_images = ["wasp2.0022.fits"]

def norm_flat(flat_file, bias_file):
    raw_flat = fits.getdata(flat_file)
    bias = fits.getdata(bias_file)
    normed_flats = (raw_flat - bias)/np.median(raw_flat - bias) 
    return normed_flats
            
def correct_data(data_file, normed_flat):
    raw_image = fits.getdata(data_file)
    corrected_image = raw_image/normed_flat
    return corrected_image

# ---------- finding how far the whole star field moved ----------

def prepare_shift(image, bin_factor=4):
    img = median_filter(np.nan_to_num(image.astype(float)), size=3)   # removes hot pixels
    ny = img.shape[0] // bin_factor * bin_factor
    nx = img.shape[1] // bin_factor * bin_factor
    img = img[:ny, :nx].reshape(ny//bin_factor, bin_factor,
                                nx//bin_factor, bin_factor).mean(axis=(1, 3))
    img = gaussian_filter(img, 1.5)
    img -= np.median(img)
    return np.clip(img, 0, None)


def find_shifts(reference_image, image, center=(0.0, 0.0), tol=40,
                exclude=None, n=1, bin_factor=4):
    # returns up to n candidate shifts (dx, dy), best first, within +/- tol of center
    # a star at (x, y) in reference_image is at (x + dx, y + dy) in image
    ref = prepare_shift(reference_image, bin_factor)
    img = prepare_shift(image, bin_factor)
    shape = (2 * ref.shape[0], 2 * ref.shape[1])        # zero-pad so shifts don't wrap around
    corr = np.fft.ifft2(np.fft.fft2(img, s=shape) *
                        np.conj(np.fft.fft2(ref, s=shape))).real

    ys = np.arange(shape[0]); ys = np.where(ys > shape[0] // 2, ys - shape[0], ys) * bin_factor
    xs = np.arange(shape[1]); xs = np.where(xs > shape[1] // 2, xs - shape[1], xs) * bin_factor

    allowed = np.outer(np.abs(ys - center[1]) <= tol, np.abs(xs - center[0]) <= tol)
    if exclude is not None:                      # skip a window that was already tried
        (ex, ey), etol = exclude
        allowed &= ~np.outer(np.abs(ys - ey) <= etol, np.abs(xs - ex) <= etol)
    corr = np.where(allowed, corr, -np.inf)

    shifts = []
    for _ in range(n):
        iy, ix = np.unravel_index(np.argmax(corr), corr.shape)
        if not np.isfinite(corr[iy, ix]):
            break
        shifts.append((float(xs[ix]), float(ys[iy])))
        near = np.outer(np.abs(ys - ys[iy]) <= 40, np.abs(xs - xs[ix]) <= 40)
        corr = np.where(near, -np.inf, corr)     # blank this peak so the next one is different
    return shifts


# ---------- refining the star's center ----------

def prepare_centroid(image, smooth_sigma=3):
    img = gaussian_filter(np.nan_to_num(image.astype(float)), smooth_sigma)
    sky = np.median(img)
    noise = 1.4826 * np.median(np.abs(img - sky))
    img = img - sky
    img[img < 3 * noise] = 0
    return img


def find_centroid(prepared, x_guess, y_guess, box_size=141):
    ny, nx = prepared.shape
    x, y = x_guess, y_guess
    for _ in range(3):
        if not (0 <= x < nx and 0 <= y < ny):
            return None
        xs, ys = centroid_sources(prepared, x, y, box_size=box_size,
                                  centroid_func=centroid_com)
        x, y = float(xs[0]), float(ys[0])
        if not (np.isfinite(x) and np.isfinite(y)):
            return None
    return x, y


def locate(corrected_data, x, y, mask_offsets, shift):
    # move the star by the shift, refine it, and check it landed where predicted
    px, py = x + shift[0], y + shift[1]
    prepared = prepare_centroid(corrected_data)
    for ox, oy in mask_offsets:
        # blank the neighbours with 0 (not NaN) so the center-of-mass sum stays finite
        prepared = mask(prepared, px + ox, py + oy, value=0.0)
    refined = find_centroid(prepared, px, py)
    if refined is None or abs(refined[0] - px) > 60 or abs(refined[1] - py) > 60:
        return None
    return refined


# ---------- photometry ----------

def curve_of_growth(corrected_image, center_x, center_y):
    r_in = 80
    r_out = 90
    nan_mask = ~np.isfinite(corrected_image)
    annulus = CircularAnnulus((center_x, center_y), r_in, r_out)
    bkg_sigma = float(ApertureStats(corrected_image, annulus, mask=nan_mask).std)
    extraction_r = np.arange(0.5, r_in, 0.5)
    snr_values = []
    for r in extraction_r:
        aperture = CircularAperture((center_x, center_y), r=r)
        

        phot_table = aperture_photometry(corrected_image, aperture, mask=nan_mask)
        flux = float(phot_table['aperture_sum'][0])
        flux_err = np.sqrt(aperture.area)*bkg_sigma
        
        snr = flux/flux_err
        snr_values.append(snr)
        
    snr_values = np.array(snr_values)
    
    if not np.any(np.isfinite(snr_values)):
        return 7.0
    max_index = np.nanargmax(snr_values)
    return float(extraction_r[max_index])


def is_saturated(raw_image, center_x, center_y, half=10):
    x, y = int(round(center_x)), int(round(center_y))
    cutout = raw_image[max(y-half, 0):y+half+1, max(x-half, 0):x+half+1]
    return np.nanmax(cutout) > 65000


def mask(image, center_x, center_y, value=np.nan):
    x, y = int(round(center_x)), int(round(center_y))
    image[max(y-10, 0):y+10, max(x-10, 0):x+10] = value   # [row, column] = [y, x]
    return image


def extract_aperture_and_annulus(corrected_image, center_x, center_y):
    aperture_radius = curve_of_growth(corrected_image, center_x, center_y)
    r_in = 80
    r_out = 90
    nan_mask = ~np.isfinite(corrected_image)
    
    aperture = CircularAperture((center_x, center_y), r=aperture_radius)
    annulus = CircularAnnulus((center_x, center_y), r_in, r_out)
    
    phot_table = aperture_photometry(corrected_image, aperture, mask=nan_mask)
    flux = phot_table['aperture_sum']
    
    bkg_stats = ApertureStats(corrected_image, annulus, mask=nan_mask)
    bkg_sigma = bkg_stats.std
    flux_err = np.sqrt(aperture.area)*bkg_sigma
    
    snr = flux/flux_err
    
    return [float(flux[0]), float(flux_err), float(snr[0])]


def write_to_flux_file(output_file, outputs):
    with open(output_file, "a", newline="") as file:
        writer = csv.writer(file)
        if os.path.getsize(output_file) == 0:
            writer.writerow(["Flux", "Flux Error", "SNR"])
        writer.writerow(outputs)


def main():
    if len(sys.argv) < 7:
        print("Usage: 'python data_reduction.py"
              " <raw data folder> <raw flats file> <bias file>"
              " <x pixel of star center> <y pixel of star center>"
              " <output file>")
        return
    raw_data_folder = sys.argv[1]
    raw_flat_filename = sys.argv[2]
    bias_filename = sys.argv[3]
    center_x_pixel = float(sys.argv[4])
    center_y_pixel = float(sys.argv[5])
    output_file = sys.argv[6]

    normed_flat = norm_flat(raw_flat_filename, bias_filename)
    
    mask_offsets = [(mx - center_x_pixel, my - center_y_pixel) for mx, my in mask_stars]

    ref_raw = None
    last_shift = (0.0, 0.0)            # shift (relative to the first image) of the last accepted frame

    for raw_data_filename in sorted(glob.glob(os.path.join(raw_data_folder, "*.fits"))):
        name = os.path.basename(raw_data_filename)
        if any(skip in name for skip in skip_images):
            print(name, "skipped as in skip list")
            continue
        
        raw_data = fits.getdata(raw_data_filename)
        corrected_data = correct_data(raw_data_filename, normed_flat)

        if ref_raw is None:
            shift = (0.0, 0.0)
            refined = locate(corrected_data, center_x_pixel, center_y_pixel, mask_offsets, shift)
            ref_raw = raw_data
        else:
            refined = None
            # normal frame: look near the last accepted shift
            for shift in find_shifts(ref_raw, raw_data, center=last_shift, n=1):
                refined = locate(corrected_data, center_x_pixel, center_y_pixel, mask_offsets, shift)
            # jump: try the best few peaks anywhere within 300 pixels
            if refined is None:
                for shift in find_shifts(ref_raw, raw_data, tol=300,
                                         exclude=(last_shift, 40), n=5):
                    refined = locate(corrected_data, center_x_pixel, center_y_pixel, mask_offsets, shift)
                    if refined is not None:
                        break

        if refined is None:
            print(name, "skipped: could not find the star")
            continue
        x, y = refined

        if is_saturated(raw_data, x, y):
            print(name, "skipped: the target is saturated")
            continue

        last_shift = shift

        print(name, "shift:", shift)
        print(f"    star position: x={x:.2f}  y={y:.2f}")

        for ox, oy in mask_offsets:
            corrected_data = mask(corrected_data, x + ox, y + oy)
        write_to_flux_file(output_file, extract_aperture_and_annulus(corrected_data, x, y))


main()
