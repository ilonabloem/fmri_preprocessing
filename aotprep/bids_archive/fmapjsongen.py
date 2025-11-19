import os
import sys
import re
import json


def fmap_jsongen(fmap_folder):
    fmap_folder = str(fmap_folder)
    subnumber = re.search("sub-\d+", fmap_folder).group()
    print("subnumber:", subnumber)

    def get_json_content(ses_num, fmap_run_num, phase_encoding_direction="j-"):
        jsondict = {"IntendedFor": [], "PhaseEncodingDirection": phase_encoding_direction}
        #func_file_template = "ses-##/func/XXX_ses-01_task-AOT_run-**_bold.nii.gz"
        func_file_template = "ses-##/func/XXX_ses-##_task-AOT_rec-nordicstc_run-**_part-mag_bold.nii.gz" 
        func_file_template = func_file_template.replace("##", "{:02d}".format(ses_num))

        func_file_template = func_file_template.replace("XXX", subnumber)
        if fmap_run_num == 1:
            # replace ** with 01 but do not change the original string
            func_file0 = func_file_template.replace("**", "01")
            jsondict["IntendedFor"].append(func_file0)
        elif fmap_run_num == 2:
            func_file0 = func_file_template.replace("**", "02")
            func_file1 = func_file_template.replace("**", "03")
            jsondict["IntendedFor"].append(func_file0)
            jsondict["IntendedFor"].append(func_file1)
        elif fmap_run_num == 3:
            func_file0 = func_file_template.replace("**", "04")
            func_file1 = func_file_template.replace("**", "05")
            jsondict["IntendedFor"].append(func_file0)
            jsondict["IntendedFor"].append(func_file1)
        elif fmap_run_num == 4:
            func_file0 = func_file_template.replace("**", "06")
            func_file1 = func_file_template.replace("**", "07")
            jsondict["IntendedFor"].append(func_file0)
            jsondict["IntendedFor"].append(func_file1)
        elif fmap_run_num == 5:
            func_file0 = func_file_template.replace("**", "08")
            func_file1 = func_file_template.replace("**", "09")
            jsondict["IntendedFor"].append(func_file0)
            jsondict["IntendedFor"].append(func_file1)
        elif fmap_run_num == 6:
            func_file0 = func_file_template.replace("**", "10")
            jsondict["IntendedFor"].append(func_file0)
        else:
            print("error: fmap run number not found")
            sys.exit(1)
        return jsondict

    for file in os.listdir(fmap_folder):
        print("processing file:", file)
        if file.endswith("nii.gz"):
            #if "epi" in file:
            if "dir-PA" in file:
                # create json file with the same name
                jsonfile = file.replace(".nii.gz", ".json")
                print("creating json file:", jsonfile)
                os.system("touch {}".format(os.path.join(fmap_folder, jsonfile)))
                # write the content
                epi_run_num = re.search("run-\d+", file).group()
                epi_run_num = int(epi_run_num.replace("run-", ""))
                ses_num = int(re.search("ses-\d+", file).group().replace("ses-", ""))
                jsondict = get_json_content(ses_num, epi_run_num, phase_encoding_direction="j-")
                with open(os.path.join(fmap_folder, jsonfile), "w") as outfile:
                    json.dump(jsondict, outfile)
            elif "dir-AP" in file:
                # create json file with the same name
                jsonfile = file.replace(".nii.gz", ".json")
                print("creating json file:", jsonfile)
                os.system("touch {}".format(os.path.join(fmap_folder, jsonfile)))
                # write the content
                epi_run_num = re.search("run-\d+", file).group()
                epi_run_num = int(epi_run_num.replace("run-", ""))
                ses_num = int(re.search("ses-\d+", file).group().replace("ses-", ""))
                jsondict = get_json_content(ses_num, epi_run_num, phase_encoding_direction="j+")
                with open(os.path.join(fmap_folder, jsonfile), "w") as outfile:
                    json.dump(jsondict, outfile)
