import os
import re


def rename(file, ses_num):
    """
    from "sub-**_ses-**_run-**_task-movie.edf"
    to "sub-***_ses-**_task-AOT_run-**_eyetrack.edf"
    """
    print("processing file:", file)
    root, file_name = os.path.split(file)
    sub_id = re.search("sub-\d+", file_name)
    ses_id = "ses-{:02d}".format(ses_num)

    run_num = re.search("run-\d+", file_name)

    sub_id = sub_id.group()
    # ses_id = ses_id.group()
    task_name = "task-AOT"
    run_num = run_num.group()

    # add another 0 to sub-01 as sub-001
    if len(sub_id) == 6:
        sub_id = sub_id[:4] + "0" + sub_id[4:]

    # rename the file
    new_file_name = (
        sub_id + "_" + ses_id + "_" + task_name + "_" + run_num + "_eyetrack.edf"
    )
    # add root path
    new_file_name = os.path.join(root, new_file_name)
    print(new_file_name)
    os.rename(file, new_file_name)


def rename_all_edf(folder, ses_num):
    for file in os.listdir(folder):
        if file.endswith(".edf"):
            #zero padding
            ses_num_str = str(ses_num).zfill(2)
            if f"ses-{ses_num_str}" in file:
                rename(os.path.join(folder, file), ses_num)

def copyedf(sorcefolder, targetfolder):
    # copy tsv files from sorcefolder to targetfolder
    for file in os.listdir(sorcefolder):
        if file.endswith(".edf"): 
            print("copying file:", file)
            os.system("cp {} {}".format(os.path.join(sorcefolder, file), targetfolder))



