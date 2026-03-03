from re import M
from textwrap import wrap
from typing import List, Union, Optional
from pathlib import Path
from tempfile import TemporaryDirectory

from ants import atropos, get_ants_data, image_read, resample_image, get_mask, apply_transforms
from ants.registration import build_template

from nipype.interfaces.ants import (
    N4BiasFieldCorrection,
    Registration,
    ApplyTransforms,
    ComposeMultiTransform,
)

import numpy as np
import nibabel as nb
import nipype
import nipype.pipeline as pe
from nipype.interfaces.utility import Function, IdentityInterface, Select
import nipype.interfaces.io as nio
import nipype.interfaces.utility as niu
import nipype.interfaces.fsl as fsl
from nipype.interfaces.fsl import maths
from nipype.interfaces.c3 import C3dAffineTool
import nitransforms as nt
from nilearn.image import concat_imgs

from sdcflows.transform import fmap_to_disp

# Newer ANTsPy: motion_correction exposed at top-level or via registration
try:
    from ants.registration.interface import motion_correction  # stable path in recent versions
except ImportError:
    # Fallbacks for newer/other layouts
    from ants.registration.registration import motion_correction  # some versions
        
from aotprep.utils import *

def no_nii_name(in_file, suffix="_mcf"):
    from pathlib import Path
    return Path(in_file.replace('.nii.gz', '')).name + suffix

no_nii_name_function = Function(
    function=no_nii_name, input_names=["in_file"], output_names=["out_name"]
)

def add_niftigz_extension(in_file):
    return in_file + ".nii.gz"

add_ngz_function = Function(
    function=add_niftigz_extension, input_names=["in_file"], output_names=["out_file"]
)

def wrap_in_list(in_arg):
    return [in_arg]

wrap_function = Function(
    function=wrap_in_list, input_names=["in_arg"], output_names=["out_list"]
)

def make_mata_file(in_file):
    import shutil
    from pathlib import Path
    from tempfile import TemporaryDirectory

    in_file = Path(in_file)
    opfn = in_file.parent / f"{in_file.name.replace('.nii.gz','')}.mat"
    shutil.copyfile(in_file, opfn)
    return opfn

make_mat_function = Function(
    function=make_mata_file, input_names=["in_file"], output_names=["out_file"]
)

def mat_to_txt(in_file):
    from pathlib import Path
    in_file = Path(in_file)
    opfn = in_file.parent / f"{in_file.name.replace('.mat','')}.txt"
    return opfn

mat_to_txt_function = Function(
    function=mat_to_txt, input_names=["in_file"], output_names=["out_file"]
)

def fmap_to_disp_wrapper(fmap_nii, ro_time, pe_dir):
    import nibabel as nb
    from sdcflows.transform import fmap_to_disp

    opfn = str(fmap_nii).replace(".nii.gz", "_disp.nii.gz")
    fmap = nb.load(fmap_nii)
    disp = fmap_to_disp(fmap, ro_time, pe_dir)
    disp.to_filename(opfn)
    return opfn

f2d_function = Function(
    function=fmap_to_disp_wrapper,
    input_names=["fmap_nii", "ro_time", "pe_dir"],
    output_names=["spatialimage"],
)

# Function for moco
def ants_moco_wrapper(
    image,
    fixed=None,
    type_of_transform="BOLDRigid",
    mask=None,
    fdOffset=50,
    outprefix="",
    verbose=True,
    output_directory=None,
    **kwargs,
):
    import shutil
    from ants import image_read, motion_correction, image_write
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import numpy as np

    ipfn = Path(image).name

    if fixed is not None:
        fixed = image_read(fixed)
    if mask is not None:
        mask = image_read(mask)
    image = image_read(image)

    res = motion_correction(
        image=image,
        fixed=fixed,
        type_of_transform=type_of_transform,
        mask=mask,
        fdOffset=fdOffset,
        outprefix=outprefix,
        verbose=verbose,
        **kwargs,
    )

    if output_directory is None:
        output_directory = Path(TemporaryDirectory().name)
    else:
        output_directory = Path(output_directory)
        output_directory.mkdir(exist_ok=True, parents=True)

    # move the mp files, in order, to the output directory
    mp_ops = []
    for i, mp in enumerate(res["motion_parameters"]):
        mp_ops.append(output_directory / f"{ipfn.replace('.nii.gz','')}_mocopars_{str(i).zfill(4)}.mat")
        shutil.copyfile(mp[0], mp_ops[-1])
    # construct output paths
    opfns = [Path(output_directory) / f"{ipfn.replace('.nii.gz','')}_mc.nii.gz",
            mp_ops,
            Path(output_directory) / f"{ipfn.replace('.nii.gz','')}_FD.txt"]
    # save whatever needs to be saved
    image_write(res["motion_corrected"], str(opfns[0]))
    np.savetxt(str(opfns[2]), res["FD"])

    return opfns

ants_moco_function = Function(
    function=ants_moco_wrapper,
    input_names=["image", "fixed", "mask", "outprefix","output_directory"],
    output_names=["motion_corrected", "motion_parameters", "FD"],
)

make_gif_function = Function(
    function=make_gif,
    input_names=["image_files", "loop", "duration", "labels"],
    output_names=["gif_path"],
)


def list_from_2(in1, in2):
    return [in1, in2]


ml_function = Function(
    function=list_from_2, input_names=["in1", "in2"], output_names=["out_list"]
)

# from spynoza sdc stuff:
# implementing the contents of b02b0.cnf in the args,
# while supplying an emtpy text file as a --config option
# gets topup going on our server.
_TOPUP_ARGS = """--warpres=24,16,14,12,10,6,4,4,4 \
--subsamp=1,1,1,1,1,1,1,1,1 \
--fwhm=8,6,4,3,3,2,1,0,0 \
--miter=5,5,5,5,5,10,10,20,20 \
--lambda=0.005,0.001,0.0001,0.000015,0.000005,0.0000005,0.00000005,0.0000000005,0.00000000001 \
--ssqlambda=1 \
--regmod=bending_energy \
--estmov=1,1,1,1,1,0,0,0,0 \
--minmet=0,0,0,0,0,1,1,1,1 \
--splineorder=3 \
--numprec=double \
--interp=spline \
--scale=1 -v"""


def create_se_fieldmap_oneblip_prep_workflow(
    name: str,
    bet_frac: float = 0.5,
    bet_robust: bool = True,
    bet_grad: float = 0,
    fieldmap_file: str = '',
    output_directory: str = '',
):
    """create_se_fieldmap_oneblip_prep_workflow takes a single blip SE image of two timepoints and prepares it for topup

    Parameters
    ----------
    name : str
        workflow name
    bet_frac : float, optional
        -f option of BET, by default 0.5
    bet_robust : bool, optional
        -r option of BET, by default True
    bet_grad : float, optional
        -g option of BET, by default 0
    fieldmap_file : str, optional
        path of the input file, by default ''
    output_directory : str, optional
        folder for the workflow to dump its outputs, by default ''

    Returns
    -------
    nipype.pipeline.engine.Workflow
        workflow object to be run for SE fieldmap preparation
    """
    import nipype.pipeline as pe
    import nipype.interfaces.fsl as fsl
    from nipype.interfaces.utility import Function, IdentityInterface, Select
    from nipype.interfaces.ants import N4BiasFieldCorrection
    import nipype.interfaces.io as nio

    se_prep_workflow = pe.Workflow(name=name)

    # nodes
    input_node = pe.Node(
        IdentityInterface(fields=["fieldmap_file", "output_directory"]),
        name="inputspec",
    )
    input_node.inputs.fieldmap_file = fieldmap_file
    input_node.inputs.output_directory = output_directory

    output_node = pe.Node(
        IdentityInterface(fields=(["brainmask", "masked_file", "mc_file", "nu_file"])),
        name="outputspec",
    )
    mean_SE = pe.Node(interface=fsl.maths.MeanImage(dimension="T"), name="mean_space")
    mcflirt_SE = pe.Node(
        interface=fsl.MCFLIRT(
            save_mats=True,
            save_plots=True,
            cost="normcorr",
            interpolation="sinc",
            # stats_imgs=True,
        ),
        name="mcflirt_SE",
    )
    nu_SE = pe.Node(interface=N4BiasFieldCorrection(dimension=3), name="nu_SE")
    bet_SE = pe.Node(
        interface=fsl.BET(
            frac=bet_frac,
            robust=bet_robust,
            vertical_gradient=bet_grad,
            mask=True
        ),
        name="bet_SE",
    )
    datasink = pe.Node(nio.DataSink(), name="sinker")
    datasink.inputs.parameterization = False


    # actual workflow
    se_prep_workflow.connect(input_node, "fieldmap_file", mcflirt_SE, "in_file")
    se_prep_workflow.connect(mcflirt_SE, "out_file", mean_SE, "in_file")
    se_prep_workflow.connect(mean_SE, "out_file", nu_SE, "input_image")
    se_prep_workflow.connect(nu_SE, "output_image", bet_SE, "in_file")

    # outputs
    se_prep_workflow.connect(input_node, "output_directory", datasink, "base_directory")
    se_prep_workflow.connect(mcflirt_SE, "par_file", datasink, "par_file")
    se_prep_workflow.connect(bet_SE, "mask_file", datasink, "brainmask")
    se_prep_workflow.connect(nu_SE, "output_image", datasink, "nu_file")
    se_prep_workflow.connect(mcflirt_SE, "out_file", datasink, "mc_file")
    # se_prep_workflow.connect(mcflirt_SE, "variance_img", datasink, "variance_img")
    # se_prep_workflow.connect(mcflirt_SE, "mean_img", datasink, "mean_img")
    se_prep_workflow.connect(mean_SE, "out_file", datasink, "mean_file")
    se_prep_workflow.connect(bet_SE, "out_file", datasink, "masked_file")

    se_prep_workflow.connect(bet_SE, "mask_file", output_node, "brainmask")
    se_prep_workflow.connect(bet_SE, "out_file", output_node, "masked_file")
    se_prep_workflow.connect(nu_SE, "output_image", output_node, "nu_file")
    se_prep_workflow.connect(mean_SE, "out_file", output_node, "mc_file")

    return se_prep_workflow


def create_inplane_anat_prep_workflow(
    name: str,
    bet_frac: float = 0.5,
    bet_robust: bool = True,
    bet_grad: float = 0,
):
    """prep_inplane_anat _summary_

    Parameters
    ----------
    name : string
        name of workflow

    """
    iap_workflow = pe.Workflow(name=name)

    # nodes
    input_node = pe.Node(IdentityInterface(fields=["inplane_anat_file", "output_directory"]), name="inputspec",)
    output_node = pe.Node(IdentityInterface(fields=(["brainmask", "masked_file"])), name="outputspec",)
    nu_gre = pe.Node(interface=N4BiasFieldCorrection(dimension=3), name="nu_gre")
    bet_IP = pe.Node(
        interface=fsl.BET(
            frac=bet_frac,
            robust=bet_robust,
            vertical_gradient=bet_grad,
            mask=True
        ),
        name="bet_IP",
    )
    datasink = pe.Node(nio.DataSink(), name="sinker")
    datasink.inputs.parameterization = False

    # actual workflow
    iap_workflow.connect(input_node, "inplane_anat_file", nu_gre, "input_image")
    iap_workflow.connect(nu_gre, "output_image", bet_IP, "in_file")

    # outputs
    iap_workflow.connect(input_node, "output_directory", datasink, "base_directory")
    iap_workflow.connect(bet_IP, "out_file", datasink, "masked_file")
    iap_workflow.connect(bet_IP, "mask_file", datasink, "brainmask")
    iap_workflow.connect(nu_gre, "output_image", datasink, "nu")

    iap_workflow.connect(bet_IP, "out_file", output_node, "masked_file")
    iap_workflow.connect(bet_IP, "mask_file", output_node, "brainmask")

    return iap_workflow


def create_se_fieldmap_workflow(
    name: str,
    topup_args: str = _TOPUP_ARGS,
    bold_pe_dir: str = "y",
    readout_time: float = 0.0380145
):
    """create_se_fieldmap_workflow calculates a fieldmap from a pair of SE images using just topup

    Parameters
    ----------
    name : string
        name of workflow

    """
    se_workflow = pe.Workflow(name=name)

    # nodes
    input_node = pe.Node(
        IdentityInterface(
            fields=[
                "fmap_files",
                "masked_inplane_anat_file",
                "output_directory",
            ]
        ),
        name="inputspec",
    )
    output_node = pe.Node(
        IdentityInterface(
            fields=(["fieldmap_dict", "moco_target", "topup_nii", "topup_field"])
        ),
        name="outputspec",
    )
    datasink = pe.Node(nio.DataSink(), name="sinker")
    datasink.inputs.parameterization = False

    # nodes
    topup_node = pe.Node(interface=fsl.TOPUP(args=topup_args), name="topup")
    convert_fmap_node = pe.Node(interface=f2d_function, name="convert_fmap")
    select_ref_node = pe.Node(interface=Select(), name="select_ref")
    select_ref_node.inputs.index = 0

    merge_fmaps = pe.Node(interface=fsl.utils.Merge(dimension="t"), name="merge_fmaps")

    wrap_gre_node = pe.Node(wrap_function, name="wrap_function")

    # first field in encoding should match bold_pe_dir, second field is the opposite
    base = bold_pe_dir.rstrip('-')          # 'y' for both 'y' and 'y-'
    is_neg = bold_pe_dir.endswith('-')      # True if 'y-'

    if is_neg:
        encoding = [base + '-', base]  # e.g. ['y-', 'y']  (first = negative, second = positive)
    else:
        encoding = [base, base + '-']  # e.g. ['y', 'y-']

    topup_node.inputs.encoding_direction = encoding
    topup_node.inputs.readout_times = [readout_time, readout_time]
    topup_node.inputs.args = topup_args

    convert_fmap_node.inputs.pe_dir = bold_pe_dir.replace("y", "j")
    convert_fmap_node.inputs.ro_time = readout_time

    # actual workflow
    # workflow connections
    se_workflow.connect(input_node, "fmap_files", merge_fmaps, "in_files")

    se_workflow.connect(merge_fmaps, "merged_file", topup_node, "in_file")
    se_workflow.connect(topup_node, "out_field", convert_fmap_node, "fmap_nii")

    se_workflow.connect(input_node, "fmap_files", select_ref_node, "inlist")

    # datasink connections
    se_workflow.connect(input_node, "output_directory", datasink, "base_directory")
    se_workflow.connect(topup_node, "out_field", datasink, "topup_field")
    se_workflow.connect(topup_node, "out_corrected", datasink, "out_corrected")
    se_workflow.connect(select_ref_node, "out", datasink, "moco_target")
    se_workflow.connect(merge_fmaps, "merged_file", datasink, "topup_nii")
    se_workflow.connect(convert_fmap_node, "spatialimage", datasink, "initial_moving_transform")

    # outputs
    se_workflow.connect(topup_node, "out_field", output_node, "topup_field")
    se_workflow.connect(topup_node, "out_corrected", output_node, "out_corrected")
    se_workflow.connect(select_ref_node, "out", output_node, "moco_target")
    se_workflow.connect(merge_fmaps, "merged_file", output_node, "topup_nii")
    se_workflow.connect(convert_fmap_node, "spatialimage", output_node, "initial_moving_transform")

    return se_workflow

def create_se2gre_fieldmap_workflow(
    name: str,
    ants_settings_dict: dict
):
    """create_se2gre_fieldmap_workflow calculates a anatomically-based fieldmap from a topup starting point

    Parameters
    ----------
    name : string
        name of workflow
    ants_settings_dict : dict
        settings to be passed to the ants registration nodes, originates from the yml file

    """
    se2gre_workflow = pe.Workflow(name=name)

    # nodes
    input_node = pe.Node(
        IdentityInterface(
            fields=[
                "moco_target",
                "initial_moving_transform",
                "masked_inplane_anat_file",
                "inplane_anat_file_mask",
                "output_directory",
            ]
        ),
        name="inputspec",
    )
    output_node = pe.Node(
        IdentityInterface(
            fields=(["SE_to_session_transform",
                     "session_to_SE_transform",
                     "inplane_to_SE_image",
                     "SE_to_inplane_image",
                     "forward_transforms"])
        ),
        name="outputspec",
    )
    datasink = pe.Node(nio.DataSink(), name="sinker")
    datasink.inputs.parameterization = False

    # nodes
    syns_reg_node = pe.Node(interface=Registration(), name="syns_reg")
    if "Combined" in ants_settings_dict.keys():
        for key, value in ants_settings_dict['Combined'].items():
            setattr(syns_reg_node.inputs, key, value)
    else:
        rigid_reg_node = pe.Node(interface=Registration(), name="rigid_reg")
        affine_reg_node = pe.Node(interface=Registration(), name="affine_reg")
        for key, value in ants_settings_dict['Rigid'].items():
            setattr(rigid_reg_node.inputs, key, value)
        for key, value in ants_settings_dict['Affine'].items():
            setattr(affine_reg_node.inputs, key, value)
        for key, value in ants_settings_dict['SyN'].items():
            setattr(syns_reg_node.inputs, key, value)

    wrap_gre_node = pe.Node(wrap_function, name="wrap_gre_function")
    wrap_se_node = pe.Node(wrap_function, name="wrap_se_function")
    wrap_imt_node = pe.Node(wrap_function, name="wrap_imt_function")

    # actual workflow
    # workflow connections
    # se2gre_workflow.connect(input_node, "masked_inplane_anat_file", wrap_gre_node, "in_arg")
    # se2gre_workflow.connect(input_node, "moco_target", wrap_se_node, "in_arg")
    # se2gre_workflow.connect(input_node, "initial_moving_transform", wrap_imt_node, "in_arg")

    # se2gre_workflow.connect(wrap_gre_node, "out_list", syns_reg_node, "moving_image")
    # se2gre_workflow.connect(wrap_se_node, "out_list", syns_reg_node, "fixed_image")

    se2gre_workflow.connect(input_node, "masked_inplane_anat_file", syns_reg_node, "fixed_image")
    se2gre_workflow.connect(input_node, "inplane_anat_file_mask", syns_reg_node, "fixed_image_masks")
    se2gre_workflow.connect(input_node, "moco_target", syns_reg_node, "moving_image")
    se2gre_workflow.connect(input_node, "initial_moving_transform", syns_reg_node, "initial_moving_transform")

    # datasink connections
    se2gre_workflow.connect(input_node, "output_directory", datasink, "base_directory")

    se2gre_workflow.connect(syns_reg_node, "composite_transform", datasink, "SE_to_session_transform")
    se2gre_workflow.connect(syns_reg_node, "inverse_composite_transform", datasink, "session_to_SE_transform")
    se2gre_workflow.connect(syns_reg_node, "warped_image", datasink, "SE_to_inplane_image")
    se2gre_workflow.connect(syns_reg_node, "inverse_warped_image", datasink, "inplane_to_SE_image")
    # se2gre_workflow.connect(syns_reg_node, "forward_transforms", datasink, "forward_transforms")

    # outputs
    se2gre_workflow.connect(syns_reg_node, "composite_transform", output_node, "SE_to_session_transform")
    se2gre_workflow.connect(syns_reg_node, "inverse_composite_transform", output_node, "session_to_SE_transform")
    se2gre_workflow.connect(syns_reg_node, "warped_image", output_node, "SE_to_inplane_image")
    se2gre_workflow.connect(syns_reg_node, "inverse_warped_image", output_node, "inplane_to_SE_image")
    # se2gre_workflow.connect(syns_reg_node, "forward_transforms", output_node, "forward_transforms")

    if not "Combined" in ants_settings_dict.keys():
        se2gre_workflow.connect(wrap_se_node, "out_list", rigid_reg_node, "fixed_image")
        se2gre_workflow.connect(wrap_se_node, "out_list", affine_reg_node, "fixed_image")
        se2gre_workflow.connect(wrap_gre_node, "out_list", rigid_reg_node, "moving_image")
        se2gre_workflow.connect(wrap_gre_node, "out_list", affine_reg_node, "moving_image")

        se2gre_workflow.connect(wrap_imt_node, "out_list", rigid_reg_node, "initial_moving_transform")
        se2gre_workflow.connect(rigid_reg_node, "composite_transform", affine_reg_node, "initial_moving_transform")
        se2gre_workflow.connect(affine_reg_node, "composite_transform", syns_reg_node, "initial_moving_transform")

        se2gre_workflow.connect(affine_reg_node, "warped_image", datasink, "affine_SE_to_inplane_image")
        se2gre_workflow.connect(affine_reg_node, "inverse_warped_image", datasink, "affine_inplane_to_SE_image")

        se2gre_workflow.connect(rigid_reg_node, "warped_image", datasink, "rigid_SE_to_inplane_image")
        se2gre_workflow.connect(rigid_reg_node, "inverse_warped_image", datasink, "rigid_inplane_to_SE_image")

    return se2gre_workflow



def create_ants_moco_workflow(name: str):
    """create_ants_moco_workflow _summary_

    Parameters
    ----------

    name : string
        name of workflow
    """
    # nodes
    input_node = pe.Node(
        IdentityInterface(
            fields=[
                "moco_target",
                "moving_img",
                "output_directory",
                "mask_file",
                "mask_kernel_size",
            ]
        ),
        name="inputspec",
    )
    output_node = pe.Node(
        IdentityInterface(fields=(["in_gif", "out_gif", "transforms", "corr_imgs"])),
        name="outputspec",
    )
    datasink = pe.Node(nio.DataSink(), name="sinker")
    datasink.inputs.parameterization = False

    # other nodes
    dilate_mask_node = pe.Node(
        maths.DilateImage(operation="max", kernel_shape="sphere"), name="dilate_mask"
    )

    moco_node = pe.Node(ants_moco_function, name="moco")
    separate_input_tps = pe.Node(fsl.Split(dimension="t"), name="separate_input_tps")
    separate_output_tps = pe.Node(fsl.Split(dimension="t"), name="separate_output_tps")

    make_input_gif_node = pe.Node(make_gif_function, name="make_input_gif")
    make_output_gif_node = pe.Node(make_gif_function, name="make_output_gif")

    # actual workflow
    moco_workflow = pe.Workflow(name=name)

    moco_workflow.connect(input_node, "moving_img", moco_node, "image")
    moco_workflow.connect(input_node, "moco_target", moco_node, "fixed")
    moco_workflow.connect(input_node, "mask_file", dilate_mask_node, "in_file")
    moco_workflow.connect(
        input_node, "mask_kernel_size", dilate_mask_node, "kernel_size"
    )
    moco_workflow.connect(dilate_mask_node, "out_file", moco_node, "mask")
    moco_workflow.connect(input_node, "output_directory", moco_node, "output_directory")


    # visualization of input
    moco_workflow.connect(input_node, "moving_img", separate_input_tps, "in_file")
    moco_workflow.connect(
        separate_input_tps, "out_files", make_input_gif_node, "image_files"
    )

    # visualization of output
    moco_workflow.connect(moco_node, "motion_corrected", separate_output_tps, "in_file")
    moco_workflow.connect(
        separate_output_tps, "out_files", make_output_gif_node, "image_files"
    )

    # datasink
    moco_workflow.connect(input_node, "output_directory", datasink, "base_directory")
    moco_workflow.connect(moco_node, "motion_corrected", datasink, "corr_imgs")
    moco_workflow.connect(moco_node, "motion_parameters", datasink, "transforms")
    moco_workflow.connect(moco_node, "FD", datasink, "FD")
    moco_workflow.connect(make_input_gif_node, "gif_path", datasink, "input_gif")
    moco_workflow.connect(make_output_gif_node, "gif_path", datasink, "output_gif")

    # outputs
    moco_workflow.connect(moco_node, "motion_corrected", output_node, "corr_imgs")
    moco_workflow.connect(moco_node, "motion_parameters", output_node, "transforms")
    moco_workflow.connect(moco_node, "FD", output_node, "FD")

    return moco_workflow

def create_mcflirt_workflow(name: str):
    """create_ants_moco_workflow _summary_

    Parameters
    ----------

    name : string
        name of workflow
    """
    # nodes
    input_node = pe.Node(
        IdentityInterface(
            fields=[
                "moco_target",
                "moving_img",
                "output_directory",
            ]
        ),
        name="inputspec",
    )
    output_node = pe.Node(
        IdentityInterface(fields=(["in_gif", "out_gif", "transforms", "corr_imgs", "stats_imgs"])),
        name="outputspec",
    )
    datasink = pe.Node(nio.DataSink(), name="sinker")
    datasink.inputs.parameterization = False

    # other nodes
    moco_node = pe.Node(
        interface=fsl.MCFLIRT(
            save_mats=True,
            save_plots=True,
            cost="normmi",
            interpolation="sinc",
            stats_imgs=False,
            dof=6,
            stages=4
        ),
        name="moco_node",
    )

    tmean_node = pe.Node(interface=fsl.maths.MeanImage(dimension="T"), name="tmean")
    tstd_node = pe.Node(interface=fsl.maths.StdImage(dimension="T"), name="tstd")
    make_mat_node = pe.MapNode(make_mat_function, name="make_mat_function", iterfield=["in_file"])
    mask_node = pe.Node(fsl.maths.ApplyMask(), name="mask_node")
    # mat_to_txt_node = pe.MapNode(mat_to_txt_function, name="mat_to_txt_function", iterfield=["in_file"])
    # no_nii_name_node = pe.Node(no_nii_name_function, name="no_nii_name")

    # make_input_gif_node = pe.Node(interface=make_gif_function, name="make_input_gif")
    # make_output_gif_node = pe.Node(interface=make_gif_function, name="make_output_gif")

    # convert_mats_node = pe.MapNode(interface=C3dAffineTool(), name="convert_mats", iterfield=["source_file"])
    # convert_mats_node.inputs.fsl2ras = True
    # convert_mats_node.inputs.itk_transform = True

    # actual workflow
    moco_workflow = pe.Workflow(name=name)

    moco_workflow.connect(input_node, "moving_img", moco_node, "in_file")
    moco_workflow.connect(input_node, "moco_target", moco_node, "ref_file")

    moco_workflow.connect(moco_node, "out_file", tmean_node, "in_file")
    moco_workflow.connect(moco_node, "out_file", tstd_node, "in_file")

    moco_workflow.connect(moco_node, "mat_file", make_mat_node, "in_file")
    # moco_workflow.connect(moco_node, "mat_file", mat_to_txt_node, "in_file")
    # moco_workflow.connect(make_mat_node, "out_file", convert_mats_node, "source_file")
    # moco_workflow.connect(mat_to_txt_node, "out_file", convert_mats_node, "itk_transform")

    # datasink
    moco_workflow.connect(input_node, "output_directory", datasink, "base_directory")
    moco_workflow.connect(mask_node, "out_file", datasink, "corr_imgs")
    moco_workflow.connect(moco_node, "rms_files", datasink, "rms_files")
    moco_workflow.connect(moco_node, "par_file", datasink, "par_file")
    moco_workflow.connect(moco_node, "mat_file", datasink, "mat_file")
    moco_workflow.connect(tstd_node, "out_file", datasink, "std_img")
    moco_workflow.connect(tmean_node, "out_file", datasink, "mean_img")

    # moco_workflow.connect(convert_mats_node, "itk_transform", datasink, "itk_transform")

    # outputs
    moco_workflow.connect(moco_node, "out_file", output_node, "corr_imgs")
    moco_workflow.connect(moco_node, "rms_files", output_node, "rms_files")
    moco_workflow.connect(moco_node, "par_file", output_node, "par_file")
    moco_workflow.connect(moco_node, "mat_file", output_node, "mat_file")
    moco_workflow.connect(tstd_node, "out_file", output_node, "std_img")
    moco_workflow.connect(tmean_node, "out_file", output_node, "mean_img")

    return moco_workflow


def split_nii(in_file, op_dir, overwrite=False):
    """split a nii file into separate files for each timepoint"""
    import nibabel as nb
    import numpy as np
    from pathlib import Path

    img = nb.load(in_file)
    nr_TRs = img.shape[3]
    opfns = [Path(op_dir) / Path(str(in_file).replace('.nii.gz', f'_tp_{str(i).zfill(4)}.nii.gz')).name
             for i in range(nr_TRs)]
    if all([opfn.exists() for opfn in opfns]) and not overwrite:
        return opfns
    else:
        data = img.get_fdata()
        for i in range(data.shape[3]):
            nb.Nifti1Image(data[..., i], img.affine, img.header).to_filename(opfns[i])
        return opfns

def warp_run_to_fiducial_epispace(in_file: Path,
                                  epi_space_file: Path,
                                  epi_space_mask_file: Path,
                                  gnl_tf_fn: Path,
                                  moco_tf_base_fn: Path,
                                  topup_aff_tf_fn: Path,
                                  greedy_run_inplane_tf_fn: Path,
                                  inplane2fiducial_tf_fn: Path,
                                  temp_dir: Path,
                                  output_dir: Path,
                                  viz_dir: Path,
                                  space_name: str,
                                  num_threads: int):
    """ warp_run_to_fiducial_epispace

    takes a functional nii file and warps it to the epi space
    it does so by concatenating the following transforms:
        - gradient nonlinearity correction
        - motion correction
        - topup correction
        - se2gre correction
        - inplane to fiducial correction
    the resulting per-TR files are concatenated into a single nii file
    which is masked by the epi space mask, the data are converted to float32,
    and the resulting file is saved in the output directory.
    a visualization of the transformation is also saved in the viz directory

    Args:
        in_file : Path
            path to the input file
        epi_space_file : Path
            path to the epi space file
        epi_space_mask_file : Path
            path to the epi space mask file
        gnl_tf_fn : Path
            path to the gradient nonlinearity transform file, ANTs format
        moco_tf_base_fn : Path
            path to the motion correction transform file, FSL mat format
        topup_aff_tf_fn : Path
            path to the topup2gre transform file, ANTs format
        greedy_run_inplane_tf_fn: Path,
            path to the fireants nonlinear warp to the inplane anatomy
        inplane2fiducial_tf_fn : Path
            path to the inplane to fiducial transform file, ANTs format
        temp_dir : Path
            path to the temporary directory
        output_dir : Path
            path to the output directory
        viz_dir : Path
            path to the visualization directory
        space_name : str
            name of the space
        num_threads : int
            number of cpus
    """
    input_files = split_nii(in_file, temp_dir, overwrite=False)
    mask = image_read(str(epi_space_mask_file))
    out_files = []
    for i in range(len(input_files)):
        nt.LinearTransformsMapping.from_filename(
            str(moco_tf_base_fn).format(TR=f'{str(i).zfill(4)}'), fmt='fsl',
            reference=input_files[i], moving=input_files[i]).to_filename(
                str(moco_tf_base_fn).format(TR=f'{str(i).zfill(4)}').replace('.mat', '-ants.txt'),
                fmt='ants')
        opf_thisTR = Path(temp_dir) / input_files[i].name.replace('.nii.gz', f'_space-{space_name}.nii.gz')
        # need to replace this to use the nipype version of apply_transforms
        # ComposeMultiTransform(dimension=3,
        #                             transforms=[gnl_tf_fn,
        #                                 str(moco_tf_base_fn).format(TR=f'{str(i).zfill(4)}').replace('.mat', '-ants.txt'),
        #                                 topup_aff_tf_fn,
        #                                 greedy_run_inplane_tf_fn,
        #                                 inplane2fiducial_tf_fn],
        #                             output_transform=Path(temp_dir) / input_files[i].name.replace('.nii.gz', '_twf.nii.gz'),
        #                             reference_image=epi_space_file).run()
        nii_out = ApplyTransforms(dimension=3,
                                  reference_image=epi_space_file,
                                   input_image=input_files[i],
                                   transforms=[
                                        gnl_tf_fn,
                                        str(moco_tf_base_fn).format(TR=f'{str(i).zfill(4)}').replace('.mat', '-ants.txt'),
                                        topup_aff_tf_fn,
                                        greedy_run_inplane_tf_fn,
                                        inplane2fiducial_tf_fn],
                                    interpolation='LanczosWindowedSinc',
                                    input_image_type=0,
                                    default_value=0,
                                    float=True,
                                    num_threads=num_threads,
                                    output_image=str(opf_thisTR)
                                    ).run()
        out_files.append(str(opf_thisTR))
        nii_out = image_read(str(opf_thisTR))
        nii_out = nii_out.mask_image(mask)
        nii_out.to_filename(str(opf_thisTR))
    total_opf = concat_imgs(out_files)
    total_opf_32 = nb.Nifti1Image(total_opf.get_fdata().astype(np.float32), total_opf.affine, total_opf.header)
    total_opf_32.to_filename(output_dir / in_file.name.replace('.nii.gz', f'_space-{space_name}.nii.gz'))
    make_mov(
        image_files=out_files,
        loop=1,
        duration=5,
        labels=None,
        opd=viz_dir / in_file.name.replace('.nii.gz', ''),
        opf=viz_dir / in_file.name.replace('.nii.gz', '.mp4')
    )
    return output_dir / in_file.name.replace('.nii.gz', f'_space-{space_name}.nii.gz')

