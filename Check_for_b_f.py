import os
import glob
import numpy as np
from astropy.io import fits

input_path = "19nov26"
output_path = "master_files"


bias = list(sorted(glob.glob(os.path.join(input_path, "bias*"))))
flat = list(sorted(glob.glob(os.path.join(input_path, "rflat*")))) #flat files in R band, in rflat2
print(f"Found {len(bias)} bias and {len(flat)} flat")

#Median of the biases
median_bias = np.median([fits.getdata(a) for a 
                         in bias], axis=0)
fits.writeto(os.path.join(output_path, "median_bias.fits"),
             median_bias, overwrite=True)

#median of the raw flats
median_flat = np.median([fits.getdata(a) for a 
                         in flat], axis=0)
hdr = fits.Header()
hdr["IMAGETYP"] = "MEDIAN FLAT"
hdr["Filter"] = "R"
hdr["NCOMBINE"] = len(flat)
fits.writeto(os.path.join(output_path, "median_flat.fits"),
             median_flat, hdr, overwrite=True)
print(f"Wrote median bias and flat files to {output_path}")

