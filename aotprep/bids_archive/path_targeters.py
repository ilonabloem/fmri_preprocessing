import os
import glob
import aotprep
import re
import yaml
from pathlib import Path

basedir = Path(aotprep.__path__[0])
pathsettings = basedir / "paths.yml"
paths = yaml.load(open(pathsettings), Loader=yaml.FullLoader)
sourcedata_root_folder = Path(paths["paths"]["sourcedata"])
nifti_processing_root_folder = Path(paths["paths"]["niftis_processing"])
niftis_archive_root_folder = Path(paths["paths"]["niftis_archive"])
metadata_root_folder = Path(paths["paths"]["metadata"])

def sourcedata_folder_targeter(sub, ses):
    '''
    target the sourcedata folder for a subject and a session number
    '''
    path = sourcedata_root_folder / "sub-{:03d}/ses-{:01d}".format(sub, ses)
    if os.path.exists(path):
        return path
    else:
        # create folder
        os.system("mkdir -p {}".format(path))
        return path


def original_nii_folder_targeter(sub, ses):
    '''
    target the original nii folder for a subject and a session number 
    '''
    folder_path = (
        nifti_processing_root_folder
        / "sub-{:03d}".format(sub)
        / "ses-{:02d}".format(ses)
    )
    if os.path.exists(folder_path):
        pass
    else:  
        os.makedirs(folder_path)
    return str(folder_path)


def archive_nii_folder_targeter(sub, ses):
    '''
    target the archive nii folder for a subject and a session number
    '''
    folder_path = (
        niftis_archive_root_folder / "sub-{:03d}".format(sub) / "ses-{:02d}".format(ses)
    )
    if os.path.exists(folder_path):
        pass
    else:  
        os.makedirs(folder_path)
    return str(folder_path)

def archive_nii_func_folder_targeter(sub, ses):
    '''
    target the archive nii func folder for a subject and a session number
    '''
    folder_path = (
        niftis_archive_root_folder / "sub-{:03d}".format(sub) / "ses-{:02d}".format(ses) / "func"
    )
    if os.path.exists(folder_path):
        pass
    else:  
        os.makedirs(folder_path)
    return str(folder_path)

def archive_nii_anat_folder_targeter(sub, ses):
    '''
    target the archive nii anat folder for a subject and a session number
    '''
    folder_path = (
        niftis_archive_root_folder / "sub-{:03d}".format(sub) / "ses-{:02d}".format(ses) / "anat"
    )
    if os.path.exists(folder_path):
        pass
    else:  
        os.makedirs(folder_path)
    return str(folder_path)

def archive_nii_fmap_folder_targeter(sub, ses):
    '''
    target the archive nii fmap folder for a subject and a session number
    '''
    folder_path = (
        niftis_archive_root_folder / "sub-{:03d}".format(sub) / "ses-{:02d}".format(ses) / "fmap"
    )
    if os.path.exists(folder_path):
        pass
    else:  
        os.makedirs(folder_path)
    return str(folder_path)

def processing_metadata_folder_targeter(sub, ses):
    """
    example:/tank/shared/2024/visual/AOT/bids_data/processing_cache/aotfull_metadata/outputs/sub-001/ses-01/main
    """
    folder_path = (
        metadata_root_folder
        / "outputs"
        / "sub-{:03d}".format(sub)
        / "ses-{:02d}".format(ses)
        / "main"
    )
    if os.path.exists(folder_path):
        pass
    else:  
        os.makedirs(folder_path)
    return str(folder_path)


def nordic_nii_folder_targeter(sub, ses):
    '''
    target the nordic nii folder for a subject and a session number
    '''
    folder_path = (
        nifti_processing_root_folder
        / "sub-{:03d}".format(sub)
        / "ses-{:02d}-nordic".format(ses)
    )
    if os.path.exists(folder_path):
        pass
    else:  
        os.makedirs(folder_path)
    return str(folder_path)


def nordic_stc_nii_folder_targeter(sub, ses):
    '''
    target the nordic stc nii folder for a subject and a session number
    '''
    folder_path = (
        nifti_processing_root_folder
        / "sub-{:03d}".format(sub)
        / "ses-{:02d}-nordic-slicetime".format(ses)
    )
    if os.path.exists(folder_path):
        pass
    else:  
        os.makedirs(folder_path)
    return str(folder_path)


def nonnordic_stc_nii_folder_targeter(sub, ses):
    '''
    target the nonnordic stc nii folder for a subject and a session number
    
    '''
    folder_path = (
        nifti_processing_root_folder
        / "sub-{:03d}".format(sub)
        / "ses-{:02d}-nonnordic-slicetime".format(ses)
    )
    if os.path.exists(folder_path):
        pass
    else:  
        os.makedirs(folder_path)
    return str(folder_path)
