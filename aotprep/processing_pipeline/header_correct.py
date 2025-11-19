from bids import BIDSLayout
import nibabel as nb
import glob
import os
import re
from aotprep.bids_archive.path_targeters import (
    original_nii_folder_targeter,
    nordic_nii_folder_targeter,
    nordic_stc_nii_folder_targeter,
    nonnordic_stc_nii_folder_targeter,
    archive_nii_func_folder_targeter,
    archive_nii_fmap_folder_targeter,
)


def set_xyzt_units(img, xyz='mm', t='sec'):
    '''
    Set the spatial and temporal units of a Nifti1Image object
    '''
    header = img.header.copy()
    header.set_xyzt_units(xyz=xyz, t=t)
    return img.__class__(img.get_fdata().copy(), img.affine, header)    

def fix_xyzt_units_file(niifile):
    '''
    Set the spatial and temporal units of a Nifti1Image file
    '''
    print("processing file:", niifile)
    img = nb.load(niifile)
    fixed_img = set_xyzt_units(img)
    fixed_img.to_filename(niifile)
    print("done")


def fix_xyzt_units_folder(niifolder):
    '''
    Set the spatial and temporal units of all Nifti1Image files in a folder
    '''
    for file in os.listdir(niifolder):
        if file.endswith(".nii.gz"):
            print("processing file:", file)
            img = nb.load(os.path.join(niifolder, file))
            fixed_img = set_xyzt_units(img)
            fixed_img.to_filename(os.path.join(niifolder, file))
            print("done")
        if file.endswith(".nii"):
            print("processing file:", file)
            img = nb.load(os.path.join(niifolder, file))
            fixed_img = set_xyzt_units(img)
            fixed_img.to_filename(os.path.join(niifolder, file))
            print("done")


def header_correct_for_nordic(undnordic_magnitude_nifti_dir, nordic_nifity_dir):
    '''
    corrcet the header of nordic files by copying the header of the corresponding magnitude files
    '''
    nordic_files = glob.glob("{}/*_magnitude_nordic.nii.gz".format(nordic_nifity_dir))
    magnitude_files = glob.glob("{}/*_magnitude.nii.gz".format(undnordic_magnitude_nifti_dir))

    for nordic_file, magnitude_file in zip(sorted(nordic_files), sorted(magnitude_files)):
        print(nordic_file)
        print(magnitude_file)
        nordic_cor_file = "{}_cor.nii.gz".format(nordic_file[:-7])
        print(nordic_cor_file)
        magnitude_image = nb.load(magnitude_file)
        nordic_image = nb.load(nordic_file)
        nordic_mat = nordic_image.get_fdata()
        nb.Nifti1Image(nordic_mat, magnitude_image.affine).to_filename(nordic_cor_file)

def header_correct_for_epi_APPA_files(sub,ses):
    original_folder = original_nii_folder_targeter(sub, ses)
    nordic_folder = nordic_nii_folder_targeter(sub, ses)
    def find_epi_original_files_from_nordic():
        AP_nordic_files = glob.glob("{}/*_dir-AP_run-*.nii.gz".format(nordic_folder))
        PA_nordic_files = glob.glob("{}/*_dir-PA_run-*.nii.gz".format(nordic_folder))
        AP_nordic_files.sort()
        PA_nordic_files.sort()
        AP_original_files = []
        PA_original_files = []
        for AP_nordic_file in AP_nordic_files:
            runtag = re.search(r'run-\d+', AP_nordic_file).group()
            AP_original_file = glob.glob("{}/*dir-AP_{}*".format(original_folder, runtag))[0]
            AP_original_files.append(AP_original_file)
            print(AP_original_file)
            print(AP_nordic_file)
        for PA_nordic_file in PA_nordic_files:
            runtag = re.search(r'run-\d+', PA_nordic_file).group()
            PA_original_file = glob.glob("{}/*dir-PA_{}*".format(original_folder, runtag))[0]
            PA_original_files.append(PA_original_file)
            print(PA_original_file)
            print(PA_nordic_file)
        return AP_original_files, AP_nordic_files, PA_original_files, PA_nordic_files
    AP_original_files, AP_nordic_files, PA_original_files, PA_nordic_files = find_epi_original_files_from_nordic()
    for AP_original_file, AP_nordic_file in zip(AP_original_files, AP_nordic_files):
        print("processing file:", AP_nordic_file)

        AP_original_image = nb.load(AP_original_file)
        AP_nordic_image = nb.load(AP_nordic_file)
        nordic_cor_file = "{}_cor.nii.gz".format(AP_nordic_file[:-7])
        AP_nordic_mat = AP_nordic_image.get_fdata()
        nb.Nifti1Image(AP_nordic_mat, AP_original_image.affine).to_filename(nordic_cor_file)

    for PA_original_file, PA_nordic_file in zip(PA_original_files, PA_nordic_files):
        print("processing file:", PA_nordic_file)
        PA_original_image = nb.load(PA_original_file)
        PA_nordic_image = nb.load(PA_nordic_file)
        nordic_cor_file = "{}_cor.nii.gz".format(PA_nordic_file[:-7])
        PA_nordic_mat = PA_nordic_image.get_fdata()
        nb.Nifti1Image(PA_nordic_mat, PA_original_image.affine).to_filename(nordic_cor_file)


def header_TR_correct_file(niifile,TR=0.9):  
    '''
    Set the TR of a Nifti1Image file header
    '''
    print("processing file:", niifile)
    img = nb.load(niifile)
    img.header['pixdim'][4] = TR
    nb.save(img, niifile)
    print("done")


def header_TR_correct_folder(niifolder,TR=0.9):  
    '''
    Set the TR of all Nifti1Image files header in a folder
    '''
    for file in os.listdir(niifolder):
        if file.endswith(".nii.gz"):
            print("processing file:", file)
            img = nb.load(os.path.join(niifolder, file))
            img.header['pixdim'][4] = TR
            nb.save(img, os.path.join(niifolder, file))
            print("done")
        if file.endswith(".nii"):
            print("processing file:", file)
            img = nb.load(os.path.join(niifolder, file))
            img.header['pixdim'][4] = TR
            nb.save(img, os.path.join(niifolder, file))
            print("done")


if __name__ == "__main__":
    header_correct_for_epi_APPA_files(1,2)
