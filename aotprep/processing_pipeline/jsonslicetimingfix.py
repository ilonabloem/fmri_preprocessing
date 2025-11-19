import os
import json


def fix_slicetiming(jsonfile):
    # read json file
    with open(jsonfile) as f:
        data = json.load(f)
        original = data["SliceTiming"]
        new = [0.0 for i in original]
        print(len(original) == len(new))
        data["SliceTiming"] = new
        # save json file
        with open(jsonfile, "w") as outfile:
            json.dump(data, outfile)


"""
if __name__ == "__main__":
    file1 = '/tank/shared/2022/arrow_of_time/aotfull/dir-PA_epi.json'
    file2 = '/tank/shared/2022/arrow_of_time/aotfull/task-AOT_bold.json'

    fix_slicetiming(file1)
    fix_slicetiming(file2)
"""
