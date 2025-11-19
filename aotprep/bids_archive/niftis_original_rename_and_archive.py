import os
import glob
import aotprep
import re
import yaml
from pathlib import Path
from aotprep.bids_archive.path_targeters import (
    original_nii_folder_targeter,
    archive_nii_folder_targeter,
    archive_nii_func_folder_targeter,
    archive_nii_anat_folder_targeter,
    archive_nii_fmap_folder_targeter,
)

basedir = Path(aotprep.__path__[0])
pathsettings = basedir / "paths.yml"
paths = yaml.load(open(pathsettings), Loader=yaml.FullLoader)
sourcedata_root_folder = Path(paths["paths"]["sourcedata"])
nifti_processing_root_folder = Path(paths["paths"]["niftis_processing"])
niftis_archive_root_folder = Path(paths["paths"]["niftis_archive"])

'''
do all the ranaming sequentially in name list then do the actual renaming and moving
the order of the renaming is important because there are some dependency between the renaming
'''


def clean_and_zeropad_runtag_for_one_file(file):
    # find the run tag
    targetruntag = re.search("run-\d+", file)
    #if there is no run tag, return the original file name
    if targetruntag is None:
        return file
    else:
        targetruntag = targetruntag.group(0)
        # zero pad the run tag
        if len(targetruntag) == 6:
            pass
        elif len(targetruntag) == 5:
            targetruntag = targetruntag[:4] + "0" + targetruntag[4:]
        fullruntag = re.search("run-\d+_\d+_\d+", file).group(0)
        # replace the full run tag with the target run tag in the filename
        newfilename = file.replace(fullruntag, targetruntag)
        print("run clean:",newfilename) 
        return newfilename


def mag_phase_tag_clean_for_one_file(file):  
    # should apply to files that after the run tag cleaning
    # replace the _mag and _phase tags with _part-mag and _part-phase
    if "_mag" in file:
        newfilename = file.replace("_magnitude", "_part-mag")
    elif "_phase" in file:
        newfilename = file.replace("_phase", "_part-phase")
    else:
        newfilename = file
    return newfilename


def add_session_tag_for_one_file(file, ses_num):
    ses_tag = "ses-{:02d}".format(ses_num)
    # find the sub tag then add the ses tag after it
    sub_tag = re.search("sub-\d+", file)#.group(0)
    if sub_tag is None:
        return file
    else:
        sub_tag = sub_tag.group(0)
        newfilename = file.replace(sub_tag, sub_tag + "_" + ses_tag)
        return newfilename


def remove_content_tag_to_suffix_for_one_file(file):
    if "fmap-epi_acq-TOPUP_" in file:
        # remove the content tag
        newfilename = file.replace("fmap-epi_acq-TOPUP_", "")
        # add the suffix
        newfilename = newfilename.replace(".nii.gz", "_epi.nii.gz")
        return newfilename
    elif "fmap-epi_acq-SE_" in file:
        # remove the content tag
        newfilename = file.replace("fmap-epi_acq-SE_", "")
        # add the suffix
        newfilename = newfilename.replace(".nii.gz", "_epi.nii.gz")
        return newfilename
    elif "fmap-B0_" in file:
        # remove the content tag
        newfilename = file.replace("fmap-B0_acq-phdiff_", "")
        # add the suffix
        newfilename = newfilename.replace(".nii.gz", "_phasediff.nii.gz")
        return newfilename
    elif "func-bold_" in file:
        # remove the content tag
        newfilename = file.replace("func-bold_", "")
        # add the suffix
        newfilename = newfilename.replace(".nii.gz", "_bold.nii.gz")
        return newfilename
    else:
        return file


def set_original_tag_for_one_file(file):
    if "_run" in file:
        newfilename = file.replace("_run", "_rec-original_run")
    else:
        newfilename = file
    return newfilename


def nii_originals_rename_all_and_move(
    sub, ses
):  # target_root_folder is the folder that contains the sub folder
    sourcefolder = original_nii_folder_targeter(sub, ses)
    filelist = glob.glob(sourcefolder + "/*.nii.gz")
    # only the name of the file
    filelist = [os.path.basename(x) for x in filelist]
    print(filelist)
    new_filelist = []
    for file in filelist:
        newfilename = clean_and_zeropad_runtag_for_one_file(file)
        newfilename = mag_phase_tag_clean_for_one_file(newfilename)
        newfilename = add_session_tag_for_one_file(newfilename, ses)
        newfilename = remove_content_tag_to_suffix_for_one_file(newfilename)
        newfilename = set_original_tag_for_one_file(newfilename)

        newfilename = str(newfilename)
        assert type(newfilename) == str
        new_filelist.append(newfilename)

    #make sure there is no None in the list and the length of the list is the same as the original list, all files are renamed
    assert None not in new_filelist
    if len(new_filelist) == len(filelist):
        print("All files renamed")
    else:
        print("Error in renaming")
    print(new_filelist)
    for i in range(len(new_filelist)):
        old_filename = filelist[i]
        if "func" in old_filename:
            targetfolder = archive_nii_func_folder_targeter(sub, ses)
        elif "anat" in old_filename:
            targetfolder = archive_nii_anat_folder_targeter(sub, ses)
        elif "fmap" in old_filename:
            targetfolder = archive_nii_fmap_folder_targeter(sub, ses)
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
        # first copy then rename
    return new_filelist
