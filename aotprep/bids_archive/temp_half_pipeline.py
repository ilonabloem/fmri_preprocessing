from aotprep.bids_archive.niftis_original_rename_and_archive import (
    nii_originals_rename_all_and_move,
)
from aotprep.bids_archive.niftis_nordic_rename_and_archive import (
    nii_nordic_rename_all_and_move,
)
from aotprep.bids_archive.niftis_nordic_stc_rename_and_archive import (
    nii_nordic_stc_rename_all_and_move,
)

from aotprep.bids_archive.final_file_compression import compress_final_stc_files

from aotprep.bids_archive.path_targeters import (
    archive_nii_func_folder_targeter,
    archive_nii_fmap_folder_targeter,
    nordic_nii_folder_targeter,
    original_nii_folder_targeter,
)
from aotprep.bids_archive.funcjsongen import func_jsongen
from aotprep.bids_archive.fmapjsongen import fmap_jsongen
from aotprep.processing_pipeline.header_correct import (
    header_TR_correct_folder,
    fix_xyzt_units_folder,
)
import yaml
from pathlib import Path
import os
import glob
import re


"""rename and archive original func files

rename and archive original anat files

rename and archive original fmap files

renmae and archive original B0 magnitude and phase files

rename and archive nordic func files

rename and archive nordicstc func files"""


def test(sub, ses):
    header_TR_correct_folder(original_nii_folder_targeter(sub, ses), 1.6)
    header_TR_correct_folder(nordic_nii_folder_targeter(sub, ses), 1.6)
    fix_xyzt_units_folder(nordic_nii_folder_targeter(sub, ses))
    fix_xyzt_units_folder(original_nii_folder_targeter(sub, ses))
    fmap_jsongen(archive_nii_fmap_folder_targeter(sub, ses))
    nii_originals_rename_all_and_move(sub, ses)
    nii_nordic_rename_all_and_move(sub, ses)
    nii_nordic_stc_rename_all_and_move(sub, ses)
    func_jsongen(archive_nii_func_folder_targeter(sub, ses))
    compress_final_stc_files(sub, ses)


#test(1, 1)
#test(2, 1)


