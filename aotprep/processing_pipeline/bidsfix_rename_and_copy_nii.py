import os
import nibabel as nib
import numpy as np
import re
import glob


def rename_func(file, ses_num):
    """
    from "sub-***_func-bold_task-AOT_run-**_**_1_magnitude_nordic_cor.nii.gz"
    to "sub-***_ses-01_task-AOT_run-**_bold.nii.gz"
    """
    print("processing file:", file)  # a complete path
    root, file_name = os.path.split(file)
    print(root)
    print(file_name)
    sub_id = re.search("sub-\d+", file_name)
    run_num = re.search("run-\d+", file_name)

    sub_id = sub_id.group()
    ses_id = "ses-{:02d}".format(ses_num)
    task_name = "task-AOT"
    run_num = run_num.group()

    # rename the file
    new_file_name = (
        sub_id + "_" + ses_id + "_" + task_name + "_" + run_num + "_bold.nii.gz"
    )

    # remove first "func-bold_"
    new_file_name = new_file_name.replace("func-bold_", "")
    # add root path
    new_file_name = os.path.join(root, new_file_name)
    print(new_file_name)
    os.rename(file, new_file_name)


def rename_fmap_epi(file, ses_num):
    # from "sub-***_ses-01_acq-nordic_dir-PA_run-**_epi.nii.gz" or "sub-***_ses-01_acq-nordic_dir-AP_run-**_epi.nii.gz"
    # to "sub-***_ses-01_acq-nordic_dir-PA_run-**_epi.nii.gz" or "sub-***_ses-01_acq-nordic_dir-AP_run-**_epi.nii.gz"
    print("processing file:", file)  # complete path
    root, file_name = os.path.split(file)
    print(root)
    print(file_name)
    sub_id = re.search("sub-\d+", file_name)

    run_num = re.search("run-\d+", file_name)

    sub_id = sub_id.group()
    ses_id = "ses-{:02d}".format(ses_num)
    task_name = "task-AOT"
    run_num = run_num.group()

    # rename the file
    if "PA" in file_name:
        new_file_name = sub_id + "_" + ses_id + "_acq-nordic_dir-PA_" + run_num + "_epi.nii.gz"
    elif "AP" in file_name:
        new_file_name = sub_id + "_" + ses_id + "_acq-nordic_dir-AP_" + run_num + "_epi.nii.gz"

    print(new_file_name)
    new_file_name = os.path.join(root, new_file_name)
    os.rename(file, new_file_name)


def rename_fmap_B0(file, ses_num):
    # from "sub-***_ses-01_acq-nordic_dir-PA_run-**_epi.nii.gz"
    # to "sub-***_ses-01_acq-nordic_dir-PA_run-**_epi.nii.gz"
    print("processing file:", file)  # complete path
    root, file_name = os.path.split(file)
    print(root)
    print(file_name)
    sub_id = re.search("sub-\d+", file_name)

    run_num = re.search("run-\d+", file_name)

    sub_id = sub_id.group()
    ses_id = "ses-{:02d}".format(ses_num)
    task_name = "task-AOT"
    run_num = run_num.group()
    run_num = "run-{:02d}".format(int(run_num[-1]))

    if "magnitude" in file_name:
        # rename the file
        new_file_name = sub_id + "_" + ses_id + "_" + run_num + "_magnitude.nii.gz"
        print(new_file_name)
        new_file_name = os.path.join(root, new_file_name)
        os.rename(file, new_file_name)
    elif "phase" in file_name:
        # rename the file
        new_file_name = sub_id + "_" + ses_id + "_" + run_num + "_phasediff.nii.gz"
        print(new_file_name)
        new_file_name = os.path.join(root, new_file_name)
        os.rename(file, new_file_name)


def rename_anat(file, ses_num):
    """
    from 'sub-***_inplane-anat_acq-GRE_TE18_15_1.nii.gz'
    to 'sub-***_ses-**_acq-GRE_inplaneT2.nii.gz'
    """
    print("processing file:", file)  # complete path
    root, file_name = os.path.split(file)
    print(root)
    print(file_name)
    sub_id = re.search("sub-\d+", file_name).group()
    ses_id = "ses-{:02d}".format(ses_num)

    # rename the file
    new_file_name = sub_id + "_" + ses_id + "_" + "acq-GRE_inplaneT2" + ".nii.gz"

    # add root path
    new_file_name = os.path.join(root, new_file_name)
    print(new_file_name)
    os.rename(file, new_file_name)


def rename_all_func(folder, ses_num):
    for file in os.listdir(folder):
        if file.endswith(".nii.gz"):
            if "func" in file:
                rename_func(os.path.join(folder, file), ses_num)


def rename_all_fmap_epi(folder, ses_num):
    for file in os.listdir(folder):
        if file.endswith(".nii.gz"):
            if "epi" in file:
                rename_fmap_epi(os.path.join(folder, file), ses_num)


def rename_all_fmap_B0(folder, ses_num):
    for file in os.listdir(folder):
        if file.endswith(".nii.gz"):
            if "B0" in file:
                rename_fmap_B0(os.path.join(folder, file), ses_num)


def rename_all_anat(folder, ses_num):
    for file in os.listdir(folder):
        if file.endswith(".nii.gz"):
            if "anat" in file:
                rename_anat(os.path.join(folder, file), ses_num)


def copy_nii_func(sourcefolder, targetfolder):
    # copy nii files from sorcefolder to targetfolder
    for file in os.listdir(sourcefolder):
        if file.endswith(".nii.gz"):
            print("copying file:", file)
            os.system("cp {} {}".format(os.path.join(sourcefolder, file), targetfolder))


def copy_nii_fmap_epi(sourcefolder, targetfolder):
    # copy nii files from sorcefolder to targetfolder
    for file in os.listdir(sourcefolder):
        if file.endswith(".nii.gz"):
            if "epi" in file:
                print("copying file:", file)
                os.system(
                    "cp {} {}".format(os.path.join(sourcefolder, file), targetfolder)
                )


def copy_nii_fmap_B0(
    sourcefolder, targetfolder
):  # sourcefolder should contain both magnitude and phasediff
    # copy nii files from sorcefolder to targetfolder
    for file in os.listdir(sourcefolder):
        if file.endswith(".nii.gz"):
            if "B0" in file:
                print("copying file:", file)
                os.system(
                    "cp {} {}".format(os.path.join(sourcefolder, file), targetfolder)
                )


def copy_nii_anat(sourcefolder, targetfolder):
    # copy nii files from sorcefolder to targetfolder
    for file in os.listdir(sourcefolder):
        if file.endswith(".nii.gz"):
            if "inplaneT2" in file:
                print("copying file:", file)
                os.system(
                    "cp {} {}".format(os.path.join(sourcefolder, file), targetfolder)
                )


def copyepiAPPAnordiccorfile(sourcefolder, targertfodler):
    # /tank/shared/2024/visual/AOT/bids_data/processing_cache/aotfull_niftis_processing/sub-001/ses-01-nordic/sub-001_ses-01_acq-nordic_dir-AP_run-01_epi_cor.nii.gz
    files = glob.glob("{}/*acq-nordic*_cor.nii.gz".format(sourcefolder))
    # print(files)
    for file in files:
        print("copying:", file)
        # for the target file name, remove the _cor
        targetfilename = file.replace("_cor", "")
        # overrite the target file in the target folder
        os.system("cp {} {}".format(file, targertfodler))
        os.system(
            "mv {} {}".format(
                targertfodler + "/" + os.path.basename(file),
                targertfodler + "/" + os.path.basename(targetfilename),
            )
        )


"""
if __name__ == "__main__":
    source_nii_func_folder = '/tank/shared/2022/arrow_of_time/aotfull_niftis/sub-002/ses-01-slicetime'
    target_nii_func_folder = '/tank/shared/2022/arrow_of_time/aotfull_1pointfix/sub-002/ses-01/func'

    source_nii_fmap_folder = '/tank/shared/2022/arrow_of_time/aotfull_niftis/sub-002/ses-01-nordic'
    target_nii_fmap_folder = '/tank/shared/2022/arrow_of_time/aotfull_1pointfix/sub-002/ses-01/fmap'

    #source_nii_anat_folder = '/tank/shared/2022/arrow_of_time/raw_data/main_exp/sub-001/ses-01/nifti'
    #target_nii_anat_folder = '/tank/shared/2022/arrow_of_time/aotfull/sub-001/ses-01/anat'
    

    #source_nii_B0_folder = '/tank/shared/2022/arrow_of_time/niftis/sub-001/ses-01_phase_included'


    copy_nii_func(source_nii_func_folder, target_nii_func_folder) 
    rename_all_func(target_nii_func_folder,1)        

    copy_nii_fmap_epi(source_nii_fmap_folder, target_nii_fmap_folder) 
    rename_all_fmap_epi(target_nii_fmap_folder,1)

    #copy_nii_fmap_B0(source_nii_B0_folder, target_nii_fmap_folder)
    #rename_all_fmap_B0(target_nii_fmap_folder,1)
    #copy_nii_anat(source_nii_anat_folder, target_nii_anat_folder)
    #rename_all_anat(target_nii_anat_folder,1)
    pass
"""
