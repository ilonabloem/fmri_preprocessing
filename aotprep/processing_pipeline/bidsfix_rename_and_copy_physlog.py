import os
import re



def rename(file,sub,ses):
    """
    from "su_26022024_0939066_11_1_func-bold_task-aot_run-**V4_SCANPHYSLOG.log
    to "sub-***_ses-**_task-AOT_run-**_scanphyslog.log"
    """

    #get the run number
    run = int(re.search("run-\d+", file).group()[-2:])

    print("processing file:", file)
    root, file_name = os.path.split(file)
    sub_id = "sub-{:03d}".format(sub)
    ses_id = "ses-{:02d}".format(ses)
    run_num = "run-{:02d}".format(run)
    task_name = "task-AOT"
    # rename the file
    new_file_name = (
        sub_id + "_" + ses_id + "_" + task_name + "_" + run_num + "_scanphyslog.log"
    )
    # add root path
    new_file_name = os.path.join(root, new_file_name)
    print(new_file_name)
    os.rename(file, new_file_name)

def rename_all_physlog(folder, sub, ses): 
    for file in os.listdir(folder):
        if file.endswith(".log"):
            rename(os.path.join(folder, file), sub, ses)

def copyphyslog(sorcefolder, targetfolder):
    # copy log files from sorcefolder to targetfolder
    for file in os.listdir(sorcefolder):
        if file.endswith(".log"): 
            print("copying file:", file)
            os.system("cp {} {}".format(os.path.join(sorcefolder, file), targetfolder))



#testfile = '/tank/shared/2024/visual/AOT/sourcedata/sub-001/ses-1/su_26022024_0939066_11_1_func-bold_task-aot_run-01V4_SCANPHYSLOG.log'

#rename(testfile,1,1)
