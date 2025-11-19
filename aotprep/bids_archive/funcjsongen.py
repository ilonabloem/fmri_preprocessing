import os
import sys
import re
import json
from pathlib import Path
import aotprep


basedir = Path(aotprep.__path__[0])
func_json_stc_template = basedir / "bids_archive/task-AOT_bold_stc.json"
func_json_original_template = basedir / "bids_archive/task-AOT_bold_original.json"
jsondict_stc = json.load(open(func_json_stc_template))
jsondict_original = json.load(open(func_json_original_template))


def func_jsongen(func_folder):
    '''
    generate json files for all the func files in the func_folder
    for stc files, use the json template for nordicstc
    for original & noridc files, use the json template for original
    '''
    file_list = os.listdir(func_folder)
    target_func_file_list_stc = [x for x in file_list if "rec-nordicstc_" in x]
    print(target_func_file_list_stc)
    for file in target_func_file_list_stc:
        jsonfile = file.replace(".nii.gz", ".json")
        jsonfile = os.path.join(func_folder, jsonfile)
        json.dump(jsondict_stc, open(jsonfile, "w"), indent=4)
        print("json file saved:", jsonfile)

    target_func_file_list_original = [x for x in file_list if "rec-original_" in x]
    print(target_func_file_list_original)
    for file in target_func_file_list_original:
        jsonfile = file.replace(".nii.gz", ".json")
        jsonfile = os.path.join(func_folder, jsonfile)
        json.dump(jsondict_original, open(jsonfile, "w"), indent=4)
        print("json file saved:", jsonfile)

    target_func_file_list_nordic = [x for x in file_list if "rec-nordic_" in x]  
    print(target_func_file_list_nordic)
    for file in target_func_file_list_nordic:
        jsonfile = file.replace(".nii.gz", ".json")
        jsonfile = os.path.join(func_folder, jsonfile)
        json.dump(jsondict_original, open(jsonfile, "w"), indent=4)
        print("json file saved:", jsonfile)

    target_func_file_list_nonnordicstc = [x for x in file_list if "rec-nonnordicstc_" in x]
    print(target_func_file_list_nonnordicstc)
    for file in target_func_file_list_nonnordicstc:
        jsonfile = file.replace(".nii.gz", ".json")
        jsonfile = os.path.join(func_folder, jsonfile)
        json.dump(jsondict_original, open(jsonfile, "w"), indent=4)
        print("json file saved:", jsonfile)

    

    
