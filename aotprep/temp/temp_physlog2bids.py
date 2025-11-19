from scanphyslog2bids.core import PhilipsPhysioLog
import os
import shutil
import warnings
import json
import glob
import nibabel as nb
import json
import aotprep
from pathlib import Path
import yaml


from aotprep.processing_pipeline.bidsfix_rename_and_copy_physlog import (
    rename_all_physlog,
    copyphyslog,
)
from aotprep.bids_archive.path_targeters import (
    original_nii_folder_targeter,
    nordic_nii_folder_targeter,
    nordic_stc_nii_folder_targeter,
    nonnordic_stc_nii_folder_targeter,
    archive_nii_func_folder_targeter,
    archive_nii_fmap_folder_targeter,
)


basedir = Path(aotprep.__path__[0])
pathsettings = basedir / "paths.yml"
paths = yaml.load(open(pathsettings), Loader=yaml.FullLoader)
sourcedata_root_folder = Path(paths["paths"]["sourcedata"])
nifti_processing_root_folder = Path(paths["paths"]["niftis_processing"])
metadata_root_folder = Path(paths["paths"]["metadata"])
final_bids_folder = Path(paths["paths"]["finalbids"])

physlogtrasform_folder = "/tank/shared/2024/visual/AOT/temp/physlogtrasform"

'''
log_file = 'my_scanphyslog_file.log'
out_dir = '~/my_bids_data'  # where the BIDSified data should be saved
deriv_dir '~/my_bids_data/physio'  # where some QC plots should be saved

# fmri_file is used to extract metadata, such as TR and number of volumes
fmri_file = 'fmri_file_associated_with_scanphyslog.nii.gz' 
fmri_img = nib.load(f)
n_dyns = fmri_img.shape[-1]
tr = np.round(fmri_img.header['pixdim'][4], 3)

# Create PhilipsPhysioLog object with info
phlog = PhilipsPhysioLog(f=log_file, tr=tr, n_dyns=ndyns, sf=496, manually_stopped=False)

# Load in data, do some preprocessing
phlog.load()

# Try to align physio data with scan data, using a particular method
# (either "vol_markers", "gradient_log", or "interpolation")
phlog.align(trigger_method='gradient_log')  # load and find vol triggers

# Write out BIDS files
phlog.to_bids(out_dir)  # writes out .tsv.gz and .json files

# Optional: plot some QC graphs for alignment and actual traces
phlog.plot_alignment(out_dir=deriv_dir)  # plots alignment with gradient
phlog.plot_traces(out_dir=deriv_dir)  # plots cardiac/resp traces
'''


def eventsfrom_path_con(sub, ses):
    # /tank/shared/2022/arrow_of_time/bids_data/aotfull_metadata/full_exp_metadata/outputs/sub-001/ses-01/main
    path = metadata_root_folder / "outputs/sub-{:03d}/ses-{:02d}/main".format(sub, ses)
    if os.path.exists(path):
        return path
    else:
        # create folder
        os.system("mkdir -p {}".format(path))
        return path


def nordic_path_con(sub, ses):
    # /tank/shared/2022/arrow_of_time/bids_data/aotfull_niftis/sub-001/ses-01-nordic
    path = nifti_processing_root_folder / "sub-{:03d}/ses-{:02d}-nordic".format(
        sub, ses
    )
    if os.path.exists(path):
        return path
    else:
        # create folder
        os.system("mkdir -p {}".format(path))
        return path


def nordic_stc_path_con(sub, ses):  # stc with nordic
    # /tank/shared/2022/arrow_of_time/bids_data/aotfull_niftis/sub-001/ses-01-nordic-slicetime
    path = (
        nifti_processing_root_folder
        / "sub-{:03d}/ses-{:02d}-nordic-slicetime".format(sub, ses)
    )
    if os.path.exists(path):
        return path
    else:
        # create folder
        os.system("mkdir -p {}".format(path))
        return path


def physlog_func_pair_targeter(sub, ses, run):
    '''
    target the physlog file and the functional nii file for a subject, session and run number
    '''
    eventsfrom_folder = eventsfrom_path_con(sub, ses)
    nordic_folder = nordic_stc_path_con(sub, ses)

    # get the physlog file
    physlog_file = glob.glob(
        str(eventsfrom_folder / "sub-{:03d}_ses-{:02d}_task-AOT_run-{:02d}_scanphyslog.log".format(sub, ses, run))
    )
    if len(physlog_file) == 1:
        physlog_file = physlog_file[0]
    else:
        raise ValueError("physlog file not found")
    
    # get the functional nii file
    nii_file = glob.glob(
        str(nordic_folder / "sub-{:03d}_func-bold_task-AOT_run-{:02d}_*_magnitude_nordic_cor.nii.gz".format(sub, run)))
    if len(nii_file) == 1:
        nii_file = nii_file[0]
    else:
        raise ValueError("nii file not found")
    
    return physlog_file, nii_file

def physlog_file2bids(sub, ses, run):
    '''
    convert a physlog file to a bids file
    '''
    physlog_file, nii_file = physlog_func_pair_targeter(sub, ses, run)
    # get the output folder
    output_folder = physlogtrasform_folder
    # get the fmri file
    fmri_file = nii_file
    # get the number of dynamics
    fmri_img = nb.load(fmri_file)
    n_dyns = fmri_img.shape[-1]
    # get the repetition time
    tr = round(fmri_img.header["pixdim"][4], 3)
    print("tr", tr)
    # create a PhilipsPhysioLog object with the info
    phlog = PhilipsPhysioLog(f=physlog_file , tr=tr, n_dyns=n_dyns, sf=496, manually_stopped=False) 
    # load in data, do some preprocessing
    phlog.load()
    # try to align physio data with scan data, using a particular method
    # (either "vol_markers", "gradient_log", or "interpolation")
    #phlog.align(trigger_method="gradient_log")  # load and find vol triggers
    # write out BIDS files
    phlog.to_bids(str(output_folder))  # writes out .tsv.gz and .json files
    # optional: plot some QC graphs for alignment and actual traces
    #phlog.plot_alignment(out_dir=str(output_folder))  # plots alignment with gradient
    #phlog.plot_traces(out_dir=str(output_folder))  # plots cardiac/resp traces
    return

def test():
    physlog_file2bids(1, 1, 1)
    return

test()
