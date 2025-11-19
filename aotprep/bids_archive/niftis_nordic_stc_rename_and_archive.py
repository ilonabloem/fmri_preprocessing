import os
import glob
import aotprep
import re
import yaml
from pathlib import Path
from aotprep.bids_archive.path_targeters import (
    nordic_stc_nii_folder_targeter,
    archive_nii_folder_targeter,
    archive_nii_func_folder_targeter,
)
from aotprep.bids_archive.niftis_original_rename_and_archive import (
    clean_and_zeropad_runtag_for_one_file,
    mag_phase_tag_clean_for_one_file,
    add_session_tag_for_one_file,
    remove_content_tag_to_suffix_for_one_file,
)

basedir = Path(aotprep.__path__[0])
pathsettings = basedir / "paths.yml"
paths = yaml.load(open(pathsettings), Loader=yaml.FullLoader)
sourcedata_root_folder = Path(paths["paths"]["sourcedata"])
nifti_processing_root_folder = Path(paths["paths"]["niftis_processing"])
niftis_archive_root_folder = Path(paths["paths"]["niftis_archive"])


def add_rec_nordic_stc_tag(file):
    """
    add rec tag before run tag
    replace _run with _rec-nordicstc_run
    """
    if "_run" in file:
        newfilename = file.replace("_run", "_rec-nordicstc_run")
    else:
        newfilename = file
    return newfilename

def clean_and_set_nordicstc_tag(file):
    if "func" in file:
        newfilename = file.replace("_nordic_cor", "")
        newfilename = newfilename.replace("_run", "_rec-nordicstc_run")
        return newfilename
    elif "fmap" in file:
        newfilename = file.replace("_nordic_cor", "")
        newfilename = newfilename.replace("_run", "_acq-nordicstc_run")
        return newfilename
    else:
        return file


def nii_nordic_stc_rename_all_and_move(sub, ses):
    """
    rename and move all the nordic stc files to the archive folder
    """
    sourcefolder = nordic_stc_nii_folder_targeter(sub, ses)
    filelist = glob.glob(sourcefolder + "/*.nii.gz")
    # only the name of the file
    filelist = [os.path.basename(x) for x in filelist]
    print(filelist)
    new_filelist = []
    for file in filelist:
        # for the incoming new pipiline that in the processing part we no not do the final stc files rename and copy
        newfilename = clean_and_zeropad_runtag_for_one_file(file)
        newfilename = clean_and_set_nordicstc_tag(newfilename)
        newfilename = mag_phase_tag_clean_for_one_file(newfilename)
        newfilename = add_session_tag_for_one_file(newfilename, ses)
        newfilename = remove_content_tag_to_suffix_for_one_file(newfilename)

        newfilename = str(newfilename)
        new_filelist.append(newfilename)

    # make sure there is no None in the list and the length of the list is the same as the original list, all files are renamed
    assert None not in new_filelist
    if len(new_filelist) == len(filelist):
        print("All files renamed")
    else:
        print("Error in renaming")
    print(new_filelist)
    for i in range(len(new_filelist)):
        targetfolder = archive_nii_func_folder_targeter(sub, ses)
        ############################ since header corrected target files are already in the target folder during the processing pipeline , we need only to rename them

        os.system(
            "cp "
            + sourcefolder
            + "/"
            + filelist[i]
            + " "
            + targetfolder
            + "/"
            + filelist[i]
        )

        os.rename(
            targetfolder + "/" + filelist[i], targetfolder + "/" + new_filelist[i]
        )
        # first copy them rename
