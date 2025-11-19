import numpy as np
import nibabel as nib
import os
import sys
import pandas as pd
import yaml
from pathlib import Path
import glob
from aotprep.bids_archive.path_targeters import (
    original_nii_folder_targeter,
    archive_nii_folder_targeter,
    archive_nii_func_folder_targeter,
    archive_nii_anat_folder_targeter,
    archive_nii_fmap_folder_targeter,
    sourcedata_folder_targeter,
    processing_metadata_folder_targeter
)

source_dir = "/tank/zhangs/AOT_code_repos/arrow_of_time_experiment/aot/data/experiment/outputs/main"
run_number = 10

def name_generate(sub, ses, run):
    """
    Generate the file name
    """
    #zero padding
    sub = str(sub).zfill(3)
    ses = str(ses).zfill(2)
    run = str(run).zfill(2)

    file_name_template = f"sub-{sub}_ses-{ses}run-{run}_task-movie"
    tsv_file = f"{file_name_template}_events.tsv"
    edf_file = f"{file_name_template}.edf"

    return tsv_file, edf_file

def namelist_generate(sub, ses):
    """
    Generate the file name
    run:1-10
    """
    #zero padding
    totallist= []
    for run in range(1, run_number+1): 
        tsv_file, edf_file = name_generate(sub, ses, run)
        print(tsv_file, edf_file)
        totallist.append(tsv_file)

    return totallist

def copytsvandedf(sub,ses):
    """
    copy tsv and edf files from source folder to target folder
    """
    source_folder = source_dir
    target_folder = processing_metadata_folder_targeter(sub, ses)
    print(f"source_folder: {source_folder}")
    print(f"target_folder: {target_folder}")
    # copy tsv files from sorcefolder to targetfolder
    for file in os.listdir(source_folder):
        if file.endswith(".tsv"):
            sub = str(sub).zfill(2)
            ses = str(ses).zfill(2)
            identifier = f"sub-{sub}_ses-{ses}"
            if identifier in file:
                print("copying file:", file)
                os.system("cp {} {}".format(os.path.join(source_folder, file), target_folder))
    # copy edf files from sorcefolder to targetfolder
    for file in os.listdir(source_folder):
        if file.endswith(".edf"):
            sub = str(sub).zfill(2)
            ses = str(ses).zfill(2)
            identifier = f"sub-{sub}_ses-{ses}"
            if identifier in file:
                print("copying file:", file)
                os.system("cp {} {}".format(os.path.join(source_folder, file), target_folder))
    return

def copyphyslog(sub,ses):
    source_folder = sourcedata_folder_targeter(sub, ses)
    target_folder = processing_metadata_folder_targeter(sub, ses)
    print(f"source_folder: {source_folder}")
    print(f"target_folder: {target_folder}")
    # copy physlog files from sorcefolder to targetfolder
    filelist = glob.glob(str(source_folder) + "/*run*_SCANPHYSLOG.log")
    if len(filelist) == 0:
        print("no physlog files found")
        return
    else:
        print("physlog files found")
        print(filelist)
        for file in filelist:
            print("copying file:", file)
            os.system("cp {} {}".format(file, target_folder))



#copytsvandedf(1,2)
copyphyslog(1,2)
