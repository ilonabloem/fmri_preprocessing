import os
import re
import glob


def raname_the_file(file):
    #remove the 'ses-2_' from the file name
    newfilename = file.replace('_ses-2', '')
    return newfilename

def rename_all_files_in_folder(folder):
    #get all the files in the folder
    filelist = glob.glob(folder + "/*")

    for file in filelist:
        newfilename = raname_the_file(file)
        os.rename(file, newfilename)

rename_all_files_in_folder(
    "/tank/shared/2024/visual/AOT/bids_data/aotfull_final/sub-001/ses-02/fmap"
)
rename_all_files_in_folder(
    "/tank/shared/2024/visual/AOT/bids_data/aotfull_final/sub-001/ses-02/func"
)
