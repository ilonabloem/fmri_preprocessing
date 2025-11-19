import os
import shutil
import warnings
import json
import glob
import nibabel as nb
import json
import aotprep
from pathlib import Path
import yaml
from aotprep.processing_pipeline.header_correct import header_correct_for_nordic
from aotprep.processing_pipeline.header_correct import fix_xyzt_units
from aotprep.processing_pipeline.header_correct import header_TR_correct
from aotprep.processing_pipeline.slicetimecorrection_blank_included import inter_for_folder
from aotprep.processing_pipeline.bidsfix_rename_and_copy_nii import *
from aotprep.processing_pipeline.bidsfix_rename_and_copy_events import rename_all_tsv, copytsv
from aotprep.bids_archive.fmapjsongen import jsongen


basedir = Path(aotprep.__path__[0])
pathsettings = basedir / "paths.yml"
paths = yaml.load(open(pathsettings), Loader=yaml.FullLoader)
sourcedata_root_folder = Path(paths["paths"]["sourcedata"])
nifti_processing_root_folder = Path(paths["paths"]["niftis_processing"])
metadata_root_folder = Path(paths["paths"]["metadata"])
final_bids_folder = (
    "/tank/shared/2022/arrow_of_time/bids_data/aotfull_1pointfix_final_nonnordic"
)


def nonnordic_stc_path_con(sub, ses):  # stc without nordic
    # /tank/shared/2022/arrow_of_time/bids_data/aotfull_niftis/sub-001/ses-01-nonnordic-slicetime
    path = (
        nifti_processing_root_folder
        / "sub-{:03d}/ses-{:02d}-nonnordic-slicetime".format(sub, ses)
    )
    if os.path.exists(path):
        return path
    else:
        # create folder
        os.system("mkdir -p {}".format(path))
        return path


def eventsfrom_path_con(sub, ses):
    # /tank/shared/2022/arrow_of_time/bids_data/aotfull_metadata/full_exp_metadata/outputs/sub-001/ses-01/main
    path = (
        metadata_root_folder
        / "full_exp_metadata/outputs/sub-{:03d}/ses-{:02d}/main".format(sub, ses)
    )
    if os.path.exists(path):
        return path
    else:
        # create folder
        os.system("mkdir -p {}".format(path))
        return path


"""
niisub1 = nii_path_con(1, 1)
niisub2 = nii_path_con(2, 1)
stcsub1 = stc_path_con(1, 1)
stcsub2 = stc_path_con(2, 1)

#inter_for_entire_folder(niisub1, stcsub1)
#inter_for_entire_folder(niisub2, stcsub2)

#rename func
rename_all_func(stcsub1, 1)
rename_all_func(stcsub2, 1)
"""

stc_folder1 = "/tank/shared/2022/arrow_of_time/bids_data/processing_cache/aotfull_niftis_processing/sub-001/ses-01-nordic-slicetime_3blanks"
stc_folder2 = "/tank/shared/2022/arrow_of_time/bids_data/processing_cache/aotfull_niftis_processing/sub-002/ses-01-nordic-slicetime_3blanks"

rename_all_func(stc_folder1, 1)
rename_all_func(stc_folder2, 1)

bids_func_folder1 = "/tank/shared/2022/arrow_of_time/bids_data/aotfull_1pointfix_final_3blanksstc/sub-001/ses-01/func"
bids_func_folder2 = "/tank/shared/2022/arrow_of_time/bids_data/aotfull_1pointfix_final_3blanksstc/sub-002/ses-01/func"

copy_nii_func(stc_folder1, bids_func_folder1)
copy_nii_func(stc_folder2, bids_func_folder2)
# correct header TR to 0.9
header_TR_correct(bids_func_folder1)
header_TR_correct(bids_func_folder2)

# correct header xyzt units
fix_xyzt_units(bids_func_folder1)
fix_xyzt_units(bids_func_folder2)


eventsfrom_folder1 = eventsfrom_path_con(1, 1)
eventsfrom_folder2 = eventsfrom_path_con(2, 1)


copytsv(eventsfrom_folder1, bids_func_folder1)
copytsv(eventsfrom_folder2, bids_func_folder2)
