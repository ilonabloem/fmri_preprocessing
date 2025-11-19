import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy import interpolate as interp

TRnumber_original = 211
multiband = 3
acq_TR = 1600  # ms
slice_duration = acq_TR / (81 / multiband)
total_time = TRnumber_original * acq_TR
pseudo_TR = 900
blank_time_points_num = 3
blank_time_len = blank_time_points_num * acq_TR
new_slice_times = np.arange(blank_time_len, total_time, pseudo_TR)
new_time_points_num = len(new_slice_times)
# change to read from the yaml file


class SliceTimeCorrecter:  # for one voxel
    def __init__(
        self, input_slice, slice_times
    ):  # np.ndarray: input_slice, np.ndarray: slice_times
        self.input_slice = input_slice
        self.slice_times = slice_times
        self.bs = interp.make_interp_spline(slice_times, input_slice, k=3, axis=0)

    def correct(self, new_slice_times):  # np.ndarray:
        return self.bs(new_slice_times)


def position_to_time(x, y, z, t_ind):  # or slice to time
    base = t_ind * acq_TR
    h = z % (81 / multiband)
    bonus = h * slice_duration
    return base + bonus


def times_for_voxel(x, y, z):  # original times
    times = []
    for t_ind in range(
        0, TRnumber_original
    ):  
        times.append(position_to_time(x, y, z, t_ind))
    return np.array(times)


def values_for_voxel(x, y, z, data):
    return data[x, y, z, :]


def inter_for_voxel(x, y, z, data):
    corrector = SliceTimeCorrecter(
        values_for_voxel(x, y, z, data), times_for_voxel(x, y, z)
    )
    return corrector.correct(new_slice_times)


def inter_for_all(data):
    new_data = np.zeros((128, 128, 81, new_time_points_num))
    for x in range(0, 128):
        for y in range(0, 128):
            for z in range(0, 81):
                new_data[x, y, z, :] = inter_for_voxel(x, y, z, data)
    return new_data


def inter_for_file(file, outputniifolder):
    print("processing file:", file)
    # check done
    if os.path.exists(os.path.join(outputniifolder, os.path.basename(file))):
        print("file already done")
        return
    img = nib.load(file)
    data = img.get_fdata()
    print(data.shape)  # （x,y,z,t) (128, 128, 81, 211)
    # check shape
    if data.shape != (128, 128, 81, TRnumber_original):
        print("wrong shape")
        return
    new_data = inter_for_all(data)
    # save the new data
    new_img = nib.Nifti1Image(new_data, img.affine, img.header)
    print("saving file:", os.path.join(outputniifolder, os.path.basename(file)))
    nib.save(new_img, os.path.join(outputniifolder, os.path.basename(file)))


def inter_for_folder_nordic(
    folder, outputniifolder
):  # for nordic & header corrected files mixed folder
    for file in os.listdir(folder):
        if file.endswith(
            "nordic_cor.nii.gz"
        ):  # nordic files that after header correction
            # if file is func
            if "func" in file:
                inter_for_file(os.path.join(folder, file), outputniifolder)


def inter_for_folder_nonnordic(  # temp func for nonnordic 
    folder, outputniifolder
):  # for nordic & header corrected files mixed folder
    for file in os.listdir(folder):
        if True:
            if "func" in file:
                if "mag" in file:
                    inter_for_file(os.path.join(folder, file), outputniifolder)


if __name__ == "__main__":
    pass
    '''
    inputniifolder1 = "/tank/shared/2022/arrow_of_time/bids_data/processing_cache/aotfull_niftis_processing/sub-001/ses-01-nordic"
    outputniifolder1 = "/tank/shared/2022/arrow_of_time/bids_data/processing_cache/aotfull_niftis_processing/sub-001/ses-01-nordic-slicetime_3blanks"
    inter_for_folder_nordic(inputniifolder1, outputniifolder1)
    
    inputniifolder2 = "/tank/shared/2022/arrow_of_time/bids_data/processing_cache/aotfull_niftis_processing/sub-002/ses-01-nordic"
    outputniifolder2 = "/tank/shared/2022/arrow_of_time/bids_data/processing_cache/aotfull_niftis_processing/sub-002/ses-01-nordic-slicetime_3blanks"
    inter_for_folder_nordic(inputniifolder2, outputniifolder2)
    '''

    




