import os
import re


def rename(file, ses_num):
    """
    from "sub-**_ses-**_run-**_task-movie_events.tsv"
    to "sub-***_ses-**_task-AOT_run-**_events.tsv"
    """
    print("processing file:", file)
    root, file_name = os.path.split(file)
    sub_id = re.search("sub-\d+", file_name)  
    ses_id = "ses-{:02d}".format(ses_num)

    run_num = re.search("run-\d+", file_name)  

    sub_id = sub_id.group()
    #ses_id = ses_id.group()
    task_name = "task-AOT" 
    run_num = run_num.group()

    # add another 0 to sub-01 as sub-001
    if len(sub_id) == 6:
        sub_id = sub_id[:4] + "0" + sub_id[4:]

    # rename the file
    new_file_name = (
        sub_id + "_" + ses_id + "_" + task_name + "_" + run_num + "_events.tsv"
    )
    # add root path
    new_file_name = os.path.join(root, new_file_name)
    print(new_file_name)
    os.rename(file, new_file_name)


def rename_all_tsv(folder, ses_num):
    for file in os.listdir(folder):
        if file.endswith(".tsv"):
            #zero padding
            ses_num_str = str(ses_num).zfill(2)
            if f"ses-{ses_num_str}" in file:
                rename(os.path.join(folder, file), ses_num)


def copytsv(sorcefolder, targetfolder):
    # copy tsv files from sorcefolder to targetfolder
    for file in os.listdir(sorcefolder):
        if file.endswith(".tsv"):
            print("copying file:", file)
            os.system("cp {} {}".format(os.path.join(sorcefolder, file), targetfolder))



'''
if __name__ == "__main__":
    source_folder = "/tank/shared/2022/arrow_of_time/aotfull_metadata/full_exp_metadata/outputs/sub2/ses1/main"
    target_folder = (
        "/tank/shared/2022/arrow_of_time/aotfull_1pointfix/sub-002/ses-01/func"
    )
    rename_all_tsv(source_folder)
    copytsv(source_folder, target_folder)
    pass
'''
