from re import M
from textwrap import wrap
from typing import List, Union, Optional
from pathlib import Path

from ants import atropos, get_ants_data, image_read, resample_image, get_mask
from ants.registration import build_template

from nipype.interfaces.ants import (
    Registration,
    ApplyTransforms,
    ComposeMultiTransform,
)

import nipype
import nipype.pipeline as pe
from nipype.interfaces.utility import Function, IdentityInterface, Select
import nipype.interfaces.io as nio
import nipype.interfaces.utility as niu
import nipype.interfaces.fsl as fsl
from nipype.interfaces.fsl import maths
from nipype.interfaces.c3 import C3dAffineTool

from sdcflows.transform import fmap_to_disp

# Newer ANTsPy: motion_correction exposed at top-level or via registration
try:
    from ants.registration.interface import motion_correction  # stable path in recent versions
except ImportError:
    # Fallbacks for newer/other layouts
    from ants.registration.registration import motion_correction  # some versions
      
from aotprep.utils import make_gif


def create_session_reg_workflow(
    name: str,
    ants_settings_dict: dict
):
    """create_session_reg_workflow _summary_

    Parameters
    ----------
    name : str
        workflow name
    ants_settings_dict : dict
        ants settings to be input into registration node

    Returns
    -------
    nipype.pipeline.engine.Workflow
        nipype workflow to be run for session registration
    """
    reg_workflow = pe.Workflow(name=name)

    # nodes
    input_node = pe.Node(IdentityInterface(fields=["inplane_anat_file",
                                                   "fiducial_anatomy_file",
                                                    "output_directory"]), name="inputspec",)
    output_node = pe.Node(IdentityInterface(fields=(["inplane_in_fiducial",
                                                     "fiducial_in_inplane",
                                                     "session_to_fiducial_transform",
                                                     "fiducial_to_session_transform",
                                                     "rigid_inplane_in_fiducial",
                                                     "affine_inplane_in_fiducial",
                                                         ])), name="outputspec",)

    datasink = pe.Node(nio.DataSink(), name="sinker")
    datasink.inputs.parameterization = False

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


    # actual workflow, registering fiducial to inplane anatomy for each session
    reg_workflow.connect(input_node, "fiducial_anatomy_file", syns_reg_node, "moving_image")
    reg_workflow.connect(input_node, "inplane_anat_file", syns_reg_node, "fixed_image")

    # outputs
    reg_workflow.connect(input_node, "output_directory", datasink, "base_directory")
    reg_workflow.connect(syns_reg_node, "composite_transform", datasink, "fiducial_to_session_transform")
    reg_workflow.connect(syns_reg_node, "inverse_composite_transform", datasink, "session_to_fiducial_transform")
    reg_workflow.connect(syns_reg_node, "warped_image", datasink, "fiducial_in_inplane")
    reg_workflow.connect(syns_reg_node, "inverse_warped_image", datasink, "inplane_in_fiducial")

    reg_workflow.connect(syns_reg_node, "composite_transform", output_node, "fiducial_to_session_transform")
    reg_workflow.connect(syns_reg_node, "inverse_composite_transform", output_node, "session_to_fiducial_transform")
    reg_workflow.connect(syns_reg_node, "warped_image", output_node, "fiducial_in_inplane")
    reg_workflow.connect(syns_reg_node, "inverse_warped_image", output_node, "inplane_in_fiducial")

    if not "Combined" in ants_settings_dict.keys():
        reg_workflow.connect(input_node, "inplane_anat_file", rigid_reg_node, "moving_image")
        reg_workflow.connect(input_node, "inplane_anat_file", affine_reg_node, "moving_image")

        reg_workflow.connect(input_node, "fiducial_anatomy_file", rigid_reg_node, "fixed_image")
        reg_workflow.connect(input_node, "fiducial_anatomy_file", affine_reg_node, "fixed_image")

        reg_workflow.connect(rigid_reg_node, "composite_transform", affine_reg_node, "initial_moving_transform")
        reg_workflow.connect(affine_reg_node, "composite_transform", syns_reg_node, "initial_moving_transform")

        reg_workflow.connect(rigid_reg_node, "warped_image", datasink, "rigid_fiducial_in_inplane")
        reg_workflow.connect(affine_reg_node, "warped_image", datasink, "affine_fiducial_in_inplane")

        reg_workflow.connect(rigid_reg_node, "warped_image", output_node, "rigid_fiducial_in_inplane")
        reg_workflow.connect(affine_reg_node, "warped_image", output_node, "affine_fiducial_in_inplane")

    return reg_workflow
