import os
import warnings
import json
import glob
import nibabel as nb
import json
import aotprep
from pathlib import Path
import yaml

from aotprep.processing_pipeline.header_correct import header_correct_for_nordic
from aotprep.processing_pipeline.header_correct import fix_xyzt_units_folder
from aotprep.processing_pipeline.header_correct import header_TR_correct_folder
from aotprep.processing_pipeline.slicetimecorrection_blank_included import (
    inter_for_folder_nordic,
    inter_for_folder_nonnordic,
)
from aotprep.processing_pipeline.header_correct import header_correct_for_epi_APPA_files

from aotprep.processing_pipeline.bidsfix_rename_and_copy_nii import *
from aotprep.processing_pipeline.bidsfix_rename_and_copy_events import (
    rename_all_tsv,
    copytsv,
)
from aotprep.processing_pipeline.bidsfix_rename_and_copy_edf import (
    rename_all_edf,
    copyedf,
)
from aotprep.processing_pipeline.bidsfix_rename_and_copy_physlog import (
    rename_all_physlog,
    copyphyslog,
)
from aotprep.bids_archive.fmapjsongen import fmap_jsongen
from aotprep.bids_archive.funcjsongen import func_jsongen
from aotprep.bids_archive.niftis_original_rename_and_archive import (
    nii_originals_rename_all_and_move,
)
from aotprep.bids_archive.niftis_nordic_rename_and_archive import (
    nii_nordic_rename_all_and_move,
)
from aotprep.bids_archive.niftis_nordic_stc_rename_and_archive import (
    nii_nordic_stc_rename_all_and_move,
)
from aotprep.bids_archive.niftis_nonnordic_stc_rename_and_archive import (
    nii_nonnordic_stc_rename_all_and_move,
)

from aotprep.bids_archive.final_file_compression import compress_final_stc_files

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


def par_rec_path_con(sub, ses):
    # /tank/shared/2022/arrow_of_time/sourcedata/sub-001/ses-1
    path = sourcedata_root_folder / "sub-{:03d}/ses-{:01d}".format(sub, ses)
    if os.path.exists(path):
        return path
    else:
        # create folder
        os.system("mkdir -p {}".format(path))
        return path


def nii_path_con(sub, ses):
    # /tank/shared/2022/arrow_of_time/bids_data/aotfull_niftis/sub-001/ses-01
    path = nifti_processing_root_folder / "sub-{:03d}/ses-{:02d}".format(sub, ses)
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


def nonnordic_stc_path_con(sub, ses):  # stc without nordic
    # /tank/shared/2022/arrow_of_time/bids_data/aotfull_niftis/sub-001/ses-01-nonnordic-slicetime
    path = (
        nifti_processing_root_folder
        / "sub-{:03d}/ses-{:02d}-nonnordic-slicetime".format(sub, ses)
    )
    if os.path.exists(path):
        return path
    else:
        # create folder
        os.system("mkdir -p {}".format(path))
        return path


def eventsfrom_path_con(sub, ses):
    # /tank/shared/2022/arrow_of_time/bids_data/aotfull_metadata/full_exp_metadata/outputs/sub-001/ses-01/main
    path = metadata_root_folder / "outputs/sub-{:03d}/ses-{:02d}/main".format(sub, ses)
    if os.path.exists(path):
        return path
    else:
        # create folder
        os.system("mkdir -p {}".format(path))
        return path


def bids_func_path_con(sub, ses):
    # /tank/shared/2022/arrow_of_time/bids_data/aotfull_1pointfix_final/sub-001/ses-01/func
    path = final_bids_folder / "sub-{:03d}/ses-{:02d}/func".format(sub, ses)
    if os.path.exists(path):
        return path
    else:
        # create folder
        os.system("mkdir -p {}".format(path))
        return path


def bids_anat_path_con(sub, ses):
    # /tank/shared/2022/arrow_of_time/bids_data/aotfull_1pointfix_final/sub-001/ses-01/anat
    path = final_bids_folder / "sub-{:03d}/ses-{:02d}/anat".format(sub, ses)
    if os.path.exists(path):
        return path
    else:
        # create folder
        os.system("mkdir -p {}".format(path))
        return path


def bids_fmap_path_con(sub, ses):
    # /tank/shared/2022/arrow_of_time/bids_data/aotfull_1pointfix_final/sub-001/ses-01/fmap
    path = final_bids_folder / "sub-{:03d}/ses-{:02d}/fmap".format(sub, ses)
    if os.path.exists(path):
        return path
    else:
        # create folder
        os.system("mkdir -p {}".format(path))
        return path


warnings.filterwarnings("ignore")
parrec_to_nii_cmd = str(basedir / "processing_pipeline" / "parrec_to_nii.py")
phase_included = 1


def processing_pipeline(sub, ses):
    # par to nii
    par_rec_folder = par_rec_path_con(sub, ses)
    print(par_rec_folder)
    nifti_folder = nii_path_con(sub, ses)
    print(nifti_folder)
    os.system(
        "python {} {} {} {}".format(
            parrec_to_nii_cmd, par_rec_folder, nifti_folder, phase_included
        )
    )

    # nii to nordic
    nordic_folder = nordic_path_con(sub, ses)
    print(nordic_folder)

    # run matlab script nordic

    scriptfolder = str(basedir / "processing_pipeline")
    # rewrite the command to use the new nordic_cor function but more easy to read
    quoted_nifti_folder = "'" + str(nifti_folder) + "'"
    quoted_nordic_folder = "'" + str(nordic_folder) + "'"
    command = f'cd {scriptfolder};pwd;module load matlab/R2020a;matlab -nodisplay -nosplash -r "local_nifti_dir={quoted_nifti_folder};output_dir={quoted_nordic_folder};nordic_cor"'

    print("start nordic")
    print(command)
    os.system(command)
    print("")

    # nordic haeader correction
    print("start nordic header correct")
    nifti_folder = nii_path_con(sub, ses)
    nordic_folder = nordic_path_con(sub, ses)
    header_correct_for_nordic(nifti_folder, nordic_folder)
    print("")

    # slice time correction for nordic data
    print("start nordic stc")
    nordic_stc_folder = nordic_stc_path_con(sub, ses)
    inter_for_folder_nordic(nordic_folder, nordic_stc_folder)
    print("")

    # slice time correction for non nordic data
    print("start non nordic stc")
    nonnordic_stc_folder = nonnordic_stc_path_con(sub, ses)
    inter_for_folder_nonnordic(nifti_folder, nonnordic_stc_folder)
    print("")

    # rename and copy events
    print("renaming and copying events")
    eventsfrom_folder = eventsfrom_path_con(sub, ses)
    bids_func_folder = bids_func_path_con(sub, ses)
    rename_all_tsv(eventsfrom_folder, ses)
    copytsv(eventsfrom_folder, bids_func_folder)
    print("")

    print("renaming and copying edf")
    rename_all_edf(eventsfrom_folder, ses)
    copyedf(eventsfrom_folder, bids_func_folder)
    print("")

    print("renaming and copying physlog")
    rename_all_physlog(eventsfrom_folder, sub, ses)
    # add a physlog2bid step then copyphyslog
    copyphyslog(
        eventsfrom_folder, bids_func_folder
    )  #############################################
    print("")

    # rename and copy anat nii
    print("renaming and copying anat")
    bids_anat_folder = bids_anat_path_con(sub, ses)
    rename_all_anat(nifti_folder, ses)
    copy_nii_anat(nifti_folder, bids_anat_folder)
    print("")

    # rename and copy fmap nii
    print("renaming and copying fmap")
    bids_fmap_folder = bids_fmap_path_con(sub, ses)
    rename_all_fmap_epi(nordic_folder, ses)
    copy_nii_fmap_epi(nordic_folder, bids_fmap_folder)
    print("")

    # generate fmap json
    print("generating fmap json")
    fmap_jsongen(bids_fmap_folder)
    print("")


def archive_pipline(sub, ses):
    '''
    print("header TR correct original nii")
    header_TR_correct_folder(original_nii_folder_targeter(sub, ses), 1.6)
    print("")
    print("header TR correct nordic nii")
    header_TR_correct_folder(nordic_nii_folder_targeter(sub, ses), 1.6)
    print("")
    print("header TR correct nordic stc nii")
    header_TR_correct_folder(nordic_stc_nii_folder_targeter(sub, ses), 0.9)
    print("")
    print("header TR correct nonnordic stc nii")
    header_TR_correct_folder(nonnordic_stc_nii_folder_targeter(sub, ses), 0.9)
    print("")
    print("fix xyzt units original nii")
    fix_xyzt_units_folder(nordic_nii_folder_targeter(sub, ses))
    print("")
    print("fix xyzt units nordic nii")
    fix_xyzt_units_folder(original_nii_folder_targeter(sub, ses))
    print("")
    print("fix xyzt units nordic stc nii")
    fix_xyzt_units_folder(nordic_stc_nii_folder_targeter(sub, ses))
    print("")
    print("fix xyzt units nonnordic stc nii")
    fix_xyzt_units_folder(nonnordic_stc_nii_folder_targeter(sub, ses))
    print("")
    print("rename and move original nii")
    fmap_jsongen(archive_nii_fmap_folder_targeter(sub, ses))
    print("")
    print("rename and move original nii")
    nii_originals_rename_all_and_move(sub, ses)
    print("")
    print("rename and move nordic nii")
    nii_nordic_rename_all_and_move(sub, ses)
    print("")
    print("rename and move nordic stc nii")
    nii_nordic_stc_rename_all_and_move(sub, ses)
    print("")
    '''
    #####################################################   maybe test next time
    print("rename and move nonnordic stc nii")
    nii_nonnordic_stc_rename_all_and_move(sub, ses)
    print("")

    print("func json gen")
    func_jsongen(archive_nii_func_folder_targeter(sub, ses))
    print("")

    '''
    header_correct_for_epi_APPA_files(sub, ses)
    copyepiAPPAnordiccorfile(
        nordic_nii_folder_targeter(sub, ses), archive_nii_fmap_folder_targeter(sub, ses)
    )
    '''
    print("compress final stc files")
    #compress_final_stc_files(sub, ses)
    print("")


# processing_pipeline(1, 2)

# archive_pipline(1, 1)


compress_final_stc_files(1, 1)
compress_final_stc_files(1, 2)
