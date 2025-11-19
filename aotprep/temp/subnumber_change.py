import os
import nibabel as nib
import numpy as np
import re

folder = "/tank/shared/2024/visual/AOT/sourcedata/sub-001/ses-2"     


def change_subtag(file, old_subtag,new_subtag):
    """
    change the subnumber in the file name
    """
    print("processing file:", file)  # a complete path
    root, file_name = os.path.split(file)
    print(root)
    print(file_name)
    sub_id = re.search(old_subtag, file_name)
    sub_id = sub_id.group()
    # rename the file
    new_file_name = file_name.replace(old_subtag, new_subtag)
    # add root path
    new_file_name = os.path.join(root, new_file_name)
    print(new_file_name)
    os.rename(file, new_file_name)
    return new_file_name

def change_subtag_in_folder(folder, old_subtag,new_subtag):
    """
    change the subnumber in the file name
    """
    for root, dirs, files in os.walk(folder):
        for file in files:
            if old_subtag in file:
                file = os.path.join(root, file)
                change_subtag(file, old_subtag,new_subtag)
    return

change_subtag_in_folder(folder, "sub-AB", "sub-001")







