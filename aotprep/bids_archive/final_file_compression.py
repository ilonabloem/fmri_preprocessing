import os
import glob
import aotprep
import re
import yaml
import nibabel as nib
from pathlib import Path

basedir = Path(aotprep.__path__[0])
pathsettings = basedir / "paths.yml"
paths = yaml.load(open(pathsettings), Loader=yaml.FullLoader)
sourcedata_root_folder = Path(paths["paths"]["sourcedata"])
nifti_processing_root_folder = Path(paths["paths"]["niftis_processing"])
niftis_archive_root_folder = Path(paths["paths"]["niftis_archive"])

from aotprep.bids_archive.path_targeters import (
    original_nii_folder_targeter,
    archive_nii_folder_targeter,
    archive_nii_func_folder_targeter,
    archive_nii_anat_folder_targeter,
    archive_nii_fmap_folder_targeter,
)

"""
do compression on the final nii files
"""


def change_dtype_from_float64_to_float32(file):
    """
    change the data type from float64 to float32
    """
    # load the file
    img = nib.load(file)
    # get the data
    data = img.get_fdata()
    # change the data type
    data = data.astype("float32")
    # save the file
    img = nib.Nifti1Image(data, img.affine, img.header)
    nib.save(img, file)


def compress_final_stc_files(sub, ses):
    """
    compress the final stc files
    """
    # get the source folder
    sourcefolder = archive_nii_func_folder_targeter(sub, ses)
    # get the file list
    # filelist = glob.glob(sourcefolder + "/*_rec-nordicstc_run*.nii.gz")
    filelist = glob.glob(sourcefolder + "/*_rec*_run*.nii.gz")
    if len(filelist) == 0:
        # try to find decompressed files
        # filelist = glob.glob(sourcefolder + "/*_rec-nordicstc_run*.nii")
        filelist = glob.glob(sourcefolder + "/*_rec*_run*.nii")
        for file in filelist:
            print("changing dtype for file: " + file)
            change_dtype_from_float64_to_float32(file)
        if len(filelist) == 0:
            print("no files found")
            return
        else:
            print("decompressed files found")
            print(filelist)
            # compress the files
            for file in filelist:
                print("compressing file: " + file)
                os.system("pigz --best " + file)
            return
    # change the data type from float64 to float32

    else:
        for file in filelist:
            print("changing dtype for file: " + file)
            change_dtype_from_float64_to_float32(file)

        # first decompress the file then compress it again in the best compression level
        for file in filelist:
            print("compressing file: " + file)
            os.system("pigz -d " + file)
            decomposed_file = re.sub(".gz", "", file)
            os.system("pigz --best " + decomposed_file)
