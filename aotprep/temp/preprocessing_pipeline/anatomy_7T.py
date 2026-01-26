"""
Anatomy 7T processing pipeline 

- Each stage is encapsulated in a function.
- main() wires stages in a reasonable order.

Notes:
- Heavy steps (registration, recon-all) can take hours. Use the run_* flags to control execution.
- This script mirrors the notebook logic but adds guards and path handling robustness.
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional, Callable, Dict
import os
import shutil
import json
import sys
import yaml
import subprocess
import logging
from datetime import datetime
from logging import StreamHandler, FileHandler, Formatter

import numpy as np
import nibabel as nb
from nilearn import image

# antspyx
from ants import (
    image_read,
    resample_image,
    average_images,
)

# nipype
import nipype.pipeline as pe
import nipype.interfaces.fsl as fsl
from nipype.interfaces.ants import (
    Registration,
    ApplyTransforms,
)
from nipype.interfaces.freesurfer.preprocess import MRIConvert


# --------------------
# Configuration & Paths
# --------------------


@dataclass
class Sessions:
    aot_ses: str = "ses-anat" # global anat
    anat_ses: str = "ses-7T01" # session my anat scan live


@dataclass
class Paths:
    data_path: Path
    bids_path: Path
    mp2rage_output_path: Path
    aot_op_path: Path
    output_temp_path: Path
    fiducial_path: Path
    sinus_atlas_folder: Path
    fs_path: Path


def load_config(config_path: Optional[Path]) -> Dict:
    """Load YAML config. If not found, raise informative error."""
    if config_path is None:
        # Mirror notebook default: parent of CWD
        config_path = Path.cwd().parent / "config.yml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config YAML not found at {config_path}")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def define_paths(
    sub: str,
    sessions: Sessions,
    data_path: Path,
    fs_base: Optional[Path] = None,
    config: Optional[Dict] = None,
) -> Paths:
    """Create all required paths and ensure output dirs exist."""
    bids_path = data_path 
    mp2rage_output_path = data_path / f"derivatives/anat-7T/{sub}"

    # Use explicit FS location if provided, else follow notebook's temp path
    if fs_base is None:
        fs_base = Path(bids_path / "derivatives" / "freesurfer")
    fs_path = fs_base / sub

    atlas_dir = data_path / "derivatives/atlases"
    if config is None:
        raise ValueError("Config dict required to define atlas paths.")
    sinus_atlas_folder = atlas_dir / config["anat"]["atlas_MNI"]

    # Outputs
    aot_op_path = mp2rage_output_path / sessions.aot_ses
    output_temp_path = mp2rage_output_path / "temp"
    fiducial_path = mp2rage_output_path / "fiducial"

    for p in [aot_op_path, output_temp_path, fiducial_path]:
        p.mkdir(exist_ok=True, parents=True)

    return Paths(
        data_path=data_path,
        bids_path=bids_path,
        mp2rage_output_path=mp2rage_output_path,
        aot_op_path=aot_op_path,
        output_temp_path=output_temp_path,
        fiducial_path=fiducial_path,
        sinus_atlas_folder=sinus_atlas_folder,
        fs_path=fs_path,
    )


def ensure_ants_in_path(ants_paths: Optional[List[str]] = None) -> None:
    """Ensure ANTs binaries are reachable in PATH."""
    if ants_paths is None:
        ants_paths = [
            "/tank/shared/software/ants/bin",
            "/opt/ANTs/bin",
        ]
    current_path = os.environ.get("PATH", "")
    for ap in ants_paths:
        if ap not in current_path:
            os.environ["PATH"] = f"{ap}:{os.environ['PATH']}"
            current_path = os.environ["PATH"]
    os.environ["ANTSPATH"] = ants_paths[0]

    try:
        which = subprocess.run(["which", "antsRegistration"], capture_output=True, text=True)
        if which.returncode == 0:
            logging.info(f"antsRegistration found at: {which.stdout.strip()}")
        else:
            logging.warning("antsRegistration not found in PATH")
    except Exception as e:
        logging.exception(f"Error checking ANTs: {e}")


def setup_logging(log_dir: Path, sub: str) -> Path:
    """Configure logging to file and console. Returns path to the log file.

    - File: <log_dir>/<sub>_anatomy_3T_<YYYYmmdd-HHMMSS>.log
    - Console: INFO and above
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_file = log_dir / f"{sub}_anatomy_3T_{ts}.log"

    logger = logging.getLogger()
    # Clear existing handlers to avoid duplicates on repeated runs
    for h in list(logger.handlers):
        logger.removeHandler(h)

    logger.setLevel(logging.INFO)
    fmt = Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = FileHandler(str(log_file))
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)

    sh = StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)

    logging.info(f"Logging initialized. File: {log_file}")
    return log_file


# --------------------
# Utility helpers
# --------------------


def clip_rescale_nii(img: Path, out_file: Path, min_val: float = 0.01, max_val: float = 12, new_int_range: int = 4096) -> None:
    im = nb.load(str(img))
    data = im.get_fdata()
    data = np.clip(data, min_val, max_val)
    data = (data - min_val) / (max_val - min_val)
    data = (data * new_int_range).astype(np.int16)
    out = nb.Nifti1Image(data, im.affine, im.header)
    out.to_filename(str(out_file))


def value_mask_nii(
    nii: Path,
    out_file: Path,
    operator: Callable[[np.ndarray, float], np.ndarray] = np.equal,
    values: List[float] | Tuple[float, ...] = (1,),
) -> None:
    im = nb.load(str(nii))
    data = im.get_fdata()
    mask = np.zeros_like(data)
    for v in values:
        mask[operator(data, v)] = 1
    out = nb.Nifti1Image(mask, im.affine, im.header)
    out.to_filename(str(out_file))


def mask_and_move_sinus(orig_file: Path, mask_file: Path, mask_name: str, orig_name: str, out_dir: Path) -> None:
    orig = nb.load(str(orig_file))
    mask = nb.load(str(mask_file))
    tmb_data = orig.get_fdata().copy()
    tmb_data[mask.get_fdata().astype(bool)] = 0
    new_nii = nb.Nifti1Image(tmb_data, orig.affine, orig.header)
    tmp_out = out_dir / f"{orig_file.name.replace('.nii.gz','')}_{mask_name}.nii.gz"
    new_nii.to_filename(tmp_out)
    shutil.move(str(orig_file), out_dir / f"{orig_file.name.replace('.nii.gz','')}_{orig_name}.nii.gz")
    shutil.move(str(tmp_out), str(orig_file))


def mask_crop_resample(
    orig_file: Path,
    mask_file: Path,
    resolution: Tuple[float, float, float],
    out_dir: Optional[Path] = None,
    mask_name: Optional[str] = None,
    orig_name: Optional[str] = None,
    plot: bool = False,
):
    """
    Mask, crop, and resample using antspyx operations.
    Writes outputs next to out_dir with suffixes.
    """
    orig_name = orig_name if orig_name is not None else orig_file.name.replace(".nii.gz", "")
    mask_name = mask_name if mask_name is not None else mask_file.name.replace(".nii.gz", "")
    out_dir = out_dir if out_dir is not None else orig_file.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    in_img = image_read(str(orig_file))
    mask = image_read(str(mask_file))

    masked = in_img.mask_image(mask)
    masked_path = out_dir / f"{orig_name}_{mask_name}.nii.gz"
    masked.to_filename(str(masked_path))

    cropped = masked.crop_image(mask)
    cropped_path = out_dir / f"{orig_name}_{mask_name}_crop.nii.gz"
    cropped.to_filename(str(cropped_path))

    resampled = cropped.resample_image(resolution)
    resampled_path = out_dir / f"{orig_name}_{mask_name}_crop_resampled.nii.gz"
    resampled.to_filename(str(resampled_path))

    return resampled_path


# --------------------
# Stages
# --------------------


def stage_find_sevenT_images(sub: str, sessions: Sessions, paths: Paths) -> Tuple[List[Path], List[Path]]:
    ses_7t_path = paths.bids_path / sub / sessions.anat7T_ses
    t1s = sorted(ses_7t_path.glob(f"anat/{sub}_{sessions.anat7T_ses}*_T1w.nii.gz"))
    t2s = sorted(ses_7t_path.glob(f"anat/{sub}_{sessions.anat7T_ses}*_T2w.nii.gz"))
    logging.info(f"Found T1w: {len(t1s)} | T2w: {len(t2s)}")
    return t1s, t2s


def stage_resample_to_05mm(files: List[Path], out_dir: Path, ses_label: str) -> List[Path]:
    out_files: List[Path] = []
    for ft in files:
        fi = image_read(str(ft))
        finn = resample_image(fi, (0.5, 0.5, 0.5), False, 4)
        of = out_dir / ft.name.replace("3Tanat", "3Tanat05")
        if of.exists():
            logging.info(f"Skip resample (exists): {of}")
        else:
            finn.to_filename(str(of))
        out_files.append(of)
    logging.info(f"Resampled {len(files)} images to 0.5mm for {ses_label}")
    return sorted(out_files)


def stage_rigid_register_and_average_T1(sevenT_T1ws05: List[Path], out_avg: Path, threads: int = 16) -> Path:
    if len(sevenT_T1ws05) < 1:
        raise ValueError("No T1w files found for rigid registration.")
    if len(sevenT_T1ws05) == 1:
        # Single image: just copy/rename
        shutil.copy(str(sevenT_T1ws05[0]), str(out_avg))
        return out_avg
    if out_avg.exists():
        logging.info(f"Skip T1 rigid/average (exists): {out_avg}")
        return out_avg

    rigid_reg_node = pe.MapNode(interface=Registration(), name="rigid_reg", iterfield=["moving_image", "output_warped_image"])
    rigid_reg_node.inputs.transforms = ["Rigid"]
    rigid_reg_node.inputs.transform_parameters = [(0.1,)]
    rigid_reg_node.inputs.number_of_iterations = [[250, 100]]
    rigid_reg_node.inputs.dimension = 3
    rigid_reg_node.inputs.metric = ["MI"]
    rigid_reg_node.inputs.metric_weight = [1]
    rigid_reg_node.inputs.radius_or_number_of_bins = [32]
    rigid_reg_node.inputs.sampling_strategy = ["Regular"]
    rigid_reg_node.inputs.sampling_percentage = [0.25]
    rigid_reg_node.inputs.convergence_threshold = [1e-7]
    rigid_reg_node.inputs.convergence_window_size = [10]
    rigid_reg_node.inputs.smoothing_sigmas = [[0, 0]]
    rigid_reg_node.inputs.sigma_units = ["vox"]
    rigid_reg_node.inputs.shrink_factors = [[2, 1]]
    rigid_reg_node.inputs.use_histogram_matching = [True]
    rigid_reg_node.inputs.winsorize_lower_quantile = 0.005
    rigid_reg_node.inputs.winsorize_upper_quantile = 0.995
    rigid_reg_node.inputs.num_threads = threads
    rigid_reg_node.inputs.float = True
    rigid_reg_node.inputs.fixed_image = str(sevenT_T1ws05[0])
    rigid_reg_node.inputs.moving_image = [str(p) for p in sevenT_T1ws05[1:]]
    rigid_reg_node.inputs.verbose = True
    rigid_reg_node.inputs.output_warped_image = [str(p).replace(".nii.gz", "_rigid.nii.gz") for p in sevenT_T1ws05[1:]]
    rigid_reg_node.run()

    to_average = [sevenT_T1ws05[0]] + [Path(str(p).replace(".nii.gz", "_rigid.nii.gz")) for p in sevenT_T1ws05[1:]]
    average_images([image_read(str(fn)) for fn in to_average]).to_filename(str(out_avg))
    return out_avg


def stage_register_T2_to_T1avg_and_average(
    sevenT_T2ws05: List[Path],
    t1_avg_brain_path: Path,
    out_avg: Path,
    threads: int = 16,
) -> Path:
    if not sevenT_T2ws05:
        raise ValueError("No T2w files found for rigid registration.")
    if out_avg.exists():
        logging.info(f"Skip T2 rigid-to-T1avg/average (exists): {out_avg}")
        return out_avg

    rigid_reg_node = pe.MapNode(interface=Registration(), name="rigid_reg_T2", iterfield=["moving_image", "output_warped_image"])
    rigid_reg_node.inputs.transforms = ["Rigid"]
    rigid_reg_node.inputs.transform_parameters = [(0.1,)]
    rigid_reg_node.inputs.number_of_iterations = [[250, 100]]
    rigid_reg_node.inputs.dimension = 3
    rigid_reg_node.inputs.metric = ["MI"]
    rigid_reg_node.inputs.metric_weight = [1]
    rigid_reg_node.inputs.radius_or_number_of_bins = [32]
    rigid_reg_node.inputs.sampling_strategy = ["Regular"]
    rigid_reg_node.inputs.sampling_percentage = [0.25]
    rigid_reg_node.inputs.convergence_threshold = [1e-7]
    rigid_reg_node.inputs.convergence_window_size = [10]
    rigid_reg_node.inputs.smoothing_sigmas = [[0, 0]]
    rigid_reg_node.inputs.sigma_units = ["vox"]
    rigid_reg_node.inputs.shrink_factors = [[2, 1]]
    rigid_reg_node.inputs.use_histogram_matching = [True]
    rigid_reg_node.inputs.winsorize_lower_quantile = 0.005
    rigid_reg_node.inputs.winsorize_upper_quantile = 0.995
    rigid_reg_node.inputs.num_threads = threads
    rigid_reg_node.inputs.float = True
    rigid_reg_node.inputs.fixed_image = str(t1_avg_brain_path)
    rigid_reg_node.inputs.moving_image = [str(p) for p in sevenT_T2ws05]
    rigid_reg_node.inputs.verbose = True
    rigid_reg_node.inputs.output_warped_image = [str(p).replace(".nii.gz", "_rigid.nii.gz") for p in sevenT_T2ws05]
    rigid_reg_node.run()

    to_average = [Path(str(p).replace(".nii.gz", "_rigid.nii.gz")) for p in sevenT_T2ws05]
    average_images([image_read(str(fn)) for fn in to_average]).to_filename(str(out_avg))
    return out_avg


def stage_clip_rescale(fiducial_path: Path, sub: str, sessions: Sessions) -> Tuple[Path, Path]:
    t1_in = fiducial_path / f"{sub}_{sessions.anat7T_ses}_T1w_first-rigid.nii.gz"
    t2_in = fiducial_path / f"{sub}_{sessions.anat7T_ses}_T2w_first-rigid.nii.gz"
    t1_out = fiducial_path / f"{sub}_{sessions.anat7T_ses}_T1w_first-rigid_clip4096.nii.gz"
    t2_out = fiducial_path / f"{sub}_{sessions.anat7T_ses}_T2w_first-rigid_clip4096.nii.gz"
    if not t1_out.exists():
        clip_rescale_nii(t1_in, t1_out, min_val=0.01, max_val=12, new_int_range=4096)
    else:
        logging.info(f"Skip clip/rescale T1 (exists): {t1_out}")
    if not t2_out.exists():
        clip_rescale_nii(t2_in, t2_out, min_val=0.01, max_val=20, new_int_range=4096)
    else:
        logging.info(f"Skip clip/rescale T2 (exists): {t2_out}")
    return t1_out, t2_out


def stage_build_recon_all_command(sub: str, t1_path: Path, t2_path: Path, fs_subjects_dir: Path, threads: int = 40) -> str:
    reconall_str = (
        f"/tank/shared/software/freesurfer_60/bin/recon-all -s {sub} "
        f"-sd {fs_subjects_dir} -all -threads {threads} "
        f"-i {t1_path} -T2 {t2_path} -T2pial -hires"
    )
    logging.info(reconall_str)
    return reconall_str


def stage_run_recon_all_initial(sub: str, t1_path: Path, t2_path: Path, fs_subjects_dir: Path, threads: int = 40) -> None:
    """Run the initial FreeSurfer recon-all end-to-end. Blocks until finished."""
    # Skip if outputs already present
    if (Path(fs_subjects_dir) / sub / "mri" / "T1.mgz").exists():
        logging.info("Skip recon-all initial (T1.mgz exists)")
        return
    cmd = [
        "/tank/shared/software/freesurfer_60/bin/recon-all",
        "-s", sub,
        "-sd", str(fs_subjects_dir),
        "-all",
        "-threads", str(threads),
        "-i", str(t1_path),
        "-T2", str(t2_path),
        "-T2pial",
        "-hires",
    ]
    logging.info("Running recon-all (initial): %s", " ".join(cmd))
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"recon-all initial run failed with exit code {res.returncode}")


def stage_convert_fs_mgz_to_nii(paths: Paths) -> Tuple[Path, Path, Path, Path]:
    FS_fiducial_T1 = paths.fs_path / "mri" / "T1.mgz"
    FS_fiducial_T2 = paths.fs_path / "mri" / "T2.mgz"
    FS_brainmask = paths.fs_path / "mri" / "brainmask.mgz"
    FS_wmmask = paths.fs_path / "mri" / "wm.mgz"

    out_files = []
    for fsf in [FS_fiducial_T1, FS_fiducial_T2, FS_brainmask, FS_wmmask]:
        nii_path = Path(str(fsf).replace(".mgz", ".nii.gz"))
        if not nii_path.exists():
            logging.info(f"Converting {fsf} -> {nii_path}")
            mc = MRIConvert(in_file=str(fsf), out_file=str(nii_path), out_type="nii")
            mc.run()          
        else:
            logging.info(f"Skip conversion (existing)-> {nii_path}")
        out_files.append(nii_path)
    
    return tuple(out_files)  # T1, T2, brainmask, wm


def stage_bet_brains(t1_nii: Path, t2_nii: Path, anat_cfg: Dict) -> Tuple[Path, Path]:
    outs = []
    for f, name in zip([t1_nii, t2_nii], ["T1w", "T2w"]):
        outp = Path(str(f).replace(".nii.gz", "_brain.nii.gz"))
        if not outp.exists():
            bet = fsl.BET(
                in_file=str(f),
                out_file=str(outp),
                frac=anat_cfg[f"7T_bet_frac_{name}"],
                robust=anat_cfg[f"7T_bet_robust_{name}"],
                vertical_gradient=anat_cfg[f"7T_bet_grad_{name}"],
                mask=True,
            )
            bet.run()
        outs.append(outp)
    return tuple(outs)  # T1_brain, T2_brain

def stage_binarize_brainmask(t1_nii: Path, t2_nii: Path, brainmask_nii: Path, anat_cfg: Dict) -> Tuple[Path, Path]:
    '''
    create brain-extracted T1/T2 using a smoothed FS brainmask
    
    anat_cfg["7T_brainmask_sigma"] (float, mm, 0 means no smoothing)
    anat_cfg["7T_brainmask_thres"] (float, mm, threshold for binarization)
   
    '''
    
    outs = []
    for f, name in zip([t1_nii, t2_nii], ["T1w", "T2w"]):
        outp = Path(str(f).replace(".nii.gz", "_brain.nii.gz"))
        if not outp.exists():

            # load to be masked image: 
            im = nb.load(str(f))
       
            # smooth brainmask to avoid any 0 intensity voxels inside brainmask
            sigma = float(anat_cfg["7T_brainmask_sigma"])
            sm_mask = Path(str(f).replace(".nii.gz", f"_brainmask_sm{sigma}.nii.gz")) 
            if not sm_mask.exists():
                smooth = fsl.maths.MathsCommand()
                smooth.inputs.in_file = str(brainmask_nii)
                smooth.inputs.args = f"-s {sigma}"
                smooth.inputs.out_file = str(sm_mask)
                smooth.run()

            # binarize smoothed brainmask
            bin_mask = Path(str(f).replace(".nii.gz", "_brain_mask.nii.gz")) 
            thres = float(anat_cfg["7T_brainmask_thres"])
            if not bin_mask.exists():
                thrbin = fsl.maths.MathsCommand()
                thrbin.inputs.in_file = str(sm_mask)
                thrbin.inputs.args = f"-thr {thres} -bin"
                thrbin.inputs.out_file = str(bin_mask)
                thrbin.run()

                # ensure header is the same as T1 (some weird small deviations in brainmask header)
                bm = nb.load(str(bin_mask))
                bm_fixed = nb.Nifti1Image(bm.get_fdata(), im.affine, im.header)
                nb.save(bm_fixed, str(bin_mask))

            # apply mask to T1/T2         
            data = im.get_fdata()
            m = nb.load(str(bin_mask)).get_fdata().astype(bool)

            masked = data * m
            nb.Nifti1Image(masked, im.affine, im.header).to_filename(str(outp))
        outs.append(outp)
            
    return tuple(outs)  # T1_brain, T2_brain

def stage_run_recon_all_autorecon23(sub: str, fs_subjects_dir: Path, threads: int = 40) -> None:
    """Run recon-all autorecon2 and autorecon3 after edits. Blocks until finished."""
    cmd = [
        "recon-all",
        "-s", sub,
        "-sd", str(fs_subjects_dir),
        "-autorecon2",
        "-autorecon3",
        "-threads", str(threads),
        "-T2pial",
        "-hires",
    ]
    logging.info("Running recon-all (autorecon2/3): %s", " ".join(cmd))
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"recon-all autorecon2/3 run failed with exit code {res.returncode}")


def stage_register_fsT2brain_to_MNI(
    fs_t2_brain: Path,
    mni_t2: Path,
    threads: int = 16,
) -> Tuple[Path, Path, Path, Path]:
    """Register FS T2 brain to MNI T2; return warped, inverse-warped, composite, inverse-composite paths."""
    reg = pe.Node(interface=Registration(), name="MNI")
    reg.inputs.transforms = ["Rigid", "Affine", "SyN"]
    reg.inputs.transform_parameters = [(0.1,), (0.1,), (0.1, 3.0, 0.0)]
    reg.inputs.number_of_iterations = [[500, 250], [500, 250], [200, 100]]
    reg.inputs.dimension = 3
    reg.inputs.metric = ["MI", "MI", "CC"]
    reg.inputs.metric_weight = [1, 1, 1]
    reg.inputs.radius_or_number_of_bins = [32, 32, 32]
    reg.inputs.sampling_strategy = ["Regular", "Random", "Random"]
    reg.inputs.sampling_percentage = [0.25, 0.25, 0.25]
    reg.inputs.convergence_threshold = [1e-7, 1e-7, 1e-6]
    reg.inputs.convergence_window_size = [10, 10, 10]
    reg.inputs.smoothing_sigmas = [[2, 0], [1, 0], [8, 4]]
    reg.inputs.sigma_units = ["mm", "mm", "mm"]
    reg.inputs.shrink_factors = [[2, 1], [2, 1], [8, 4]]
    reg.inputs.use_histogram_matching = [True, True, True]
    reg.inputs.winsorize_lower_quantile = 0.005
    reg.inputs.winsorize_upper_quantile = 0.995
    reg.inputs.num_threads = threads
    reg.inputs.float = True
    reg.inputs.write_composite_transform = True
    reg.inputs.output_inverse_warped_image = True
    reg.inputs.fixed_image = [str(mni_t2)]
    reg.inputs.moving_image = str(fs_t2_brain)

    prefix = str(fs_t2_brain).replace(".nii.gz", "_")
    reg.inputs.output_transform_prefix = prefix
    reg.inputs.verbose = True
    reg.inputs.output_warped_image = str(fs_t2_brain).replace(".nii.gz", "_MNI.nii.gz")
    reg.inputs.output_inverse_warped_image = str(fs_t2_brain).replace(".nii.gz", "_brain_MNI-inv.nii.gz")
    warped = Path(str(fs_t2_brain).replace(".nii.gz", "_MNI.nii.gz"))
    inv_warped = Path(str(fs_t2_brain).replace(".nii.gz", "_brain_MNI-inv.nii.gz"))
    composite = Path(str(fs_t2_brain).replace(".nii.gz", "_Composite.h5"))
    inv_composite = Path(str(fs_t2_brain).replace(".nii.gz", "_InverseComposite.h5"))
    if warped.exists() and inv_warped.exists() and composite.exists() and inv_composite.exists():
        logging.info("Skip MNI registration (all outputs exist)")
        return warped, inv_warped, composite, inv_composite

    reg.run()
    return warped, inv_warped, composite, inv_composite


def stage_copy_MNI_outputs(paths: Paths, sub: str, fs_t2_brain: Path) -> None:
    mni_dir = paths.data_path / "derivatives" / "transforms" / sub / "MNI"
    mni_dir.mkdir(exist_ok=True, parents=True)
    cp_files = {
        "MNIT2brain_in_fiducial.nii.gz": str(fs_t2_brain).replace(".nii.gz", "_brain_MNI-inv.nii.gz"),
        "fiducialT2brain_in_MNI.nii.gz": str(fs_t2_brain).replace(".nii.gz", "_MNI.nii.gz"),
        "MNI_to_fiducial.h5": str(fs_t2_brain).replace(".nii.gz", "_InverseComposite.h5"),
        "fiducial_to_MNI.h5": str(fs_t2_brain).replace(".nii.gz", "_Composite.h5"),
    }
    for k, v in cp_files.items():
        dst = mni_dir / k
        if Path(v).exists():
            if dst.exists():
                logging.info(f"Skip copy MNI output (exists): {dst}")
            else:
                shutil.copy(v, dst)


def stage_apply_sinus_mask(sinus_atlas_mask_in_MNI: Path, fs_t2_brain: Path) -> Path:
    """Warp sinus atlas (in MNI) into FS T2 brain space using inverse composite transform."""
    antsapply = pe.Node(interface=ApplyTransforms(), name="antsapply")
    antsapply.inputs.dimension = 3
    antsapply.inputs.input_image = str(sinus_atlas_mask_in_MNI)
    antsapply.inputs.reference_image = str(fs_t2_brain)
    antsapply.inputs.transforms = str(fs_t2_brain).replace(".nii.gz", "_InverseComposite.h5")
    antsapply.inputs.interpolation = "NearestNeighbor"
    out_img = str(fs_t2_brain).replace(".nii.gz", "_sinus_mask.nii.gz")
    antsapply.inputs.output_image = out_img
    if Path(out_img).exists():
        logging.info(f"Skip apply sinus mask (exists): {out_img}")
        return Path(out_img)
    antsapply.run()
    return Path(out_img)


def stage_compute_T1_over_T2(t1_nii: Path, t2_nii: Path) -> Path:
    out_path = Path(str(t1_nii).replace("T1.nii.gz", "T12.nii.gz"))
    if out_path.exists():
        logging.info(f"Skip T1/T2 compute (exists): {out_path}")
        return out_path
    image.math_img("img1 / img2", img1=str(t1_nii), img2=str(t2_nii)).to_filename(str(out_path))
    return out_path


def stage_fs_cortex_masks(paths: Paths, sub: str, anat_cfg: Dict) -> Tuple[Path, Path, Path]:
    ribbon = paths.fs_path / "mri" / "ribbon.mgz"
    ribbon_nii = paths.fs_path / "mri" / "ribbon.nii.gz"
    if not ribbon_nii.exists():
        MRIConvert(in_file=str(ribbon), out_file=str(ribbon_nii), out_type="nii").run()
    lh_value, rh_value = 3, 42
    base = paths.fiducial_path / f"{sub}_FScortexGM"
    base_mask = base.with_suffix(".nii.gz")
    if not base_mask.exists():
        value_mask_nii(ribbon_nii, base_mask, operator=np.equal, values=[lh_value, rh_value])
    else:
        logging.info(f"Skip cortex GM mask (exists): {base_mask}")

    # Smooth and dilate via thresholding
    sm_path = paths.fiducial_path / f"{sub}_FScortexGM_sm.nii.gz"
    if not sm_path.exists():
        gm_mask = image_read(str(base_mask))
        sm = gm_mask.smooth_image(anat_cfg["mask_smoothing_fwhm"])  # type: ignore[index]
        sm.to_filename(str(sm_path))
    else:
        logging.info(f"Skip cortex GM smooth (exists): {sm_path}")

    dil_path = paths.fiducial_path / f"{sub}_FScortexGM_dil.nii.gz"
    if not dil_path.exists():
        value_mask_nii(sm_path, dil_path, operator=np.greater, values=[anat_cfg["mask_threshold_value"]])
    else:
        logging.info(f"Skip cortex GM dilated mask (exists): {dil_path}")
    return base_mask, sm_path, dil_path


def stage_sinus_and_mask_fs_volumes(
    fs_t2_brain: Path,
    sinus_mask_fs_space: Path,
    fs_brainmask_nii: Path,
    fs_wm_nii: Path,
    sub_specific_threshold: float,
) -> Tuple[Path, Path]:
    # Build data-driven T2 sinus mask intersected with atlas-constrained mask
    FS_sinusmask = Path(str(fs_t2_brain).replace(".nii.gz", "_brain_sinus.nii.gz"))
    bm_backup = fs_brainmask_nii.parent / (fs_brainmask_nii.stem + "_FS-orig.nii.gz")
    wm_backup = fs_wm_nii.parent / (fs_wm_nii.stem + "_FS-orig.nii.gz")
    if FS_sinusmask.exists() and bm_backup.exists() and wm_backup.exists():
        logging.info("Skip sinus masking (outputs and backups exist)")
        return fs_brainmask_nii, fs_wm_nii

    T2 = nb.load(str(Path(str(fs_t2_brain).replace(".nii.gz", "_brain.nii.gz"))))
    sinus_mask = nb.load(str(sinus_mask_fs_space))
    T2_mask = nb.Nifti1Image((T2.get_fdata() < sub_specific_threshold) & sinus_mask.get_fdata().astype(bool), T2.affine, T2.header)
    T2_mask.to_filename(str(FS_sinusmask))

    # Mask brainmask and wm
    for f in [fs_brainmask_nii, fs_wm_nii]:
        mask_and_move_sinus(orig_file=f, mask_file=FS_sinusmask, mask_name="T2sinus", orig_name="FS-orig", out_dir=f.parent)

    # Convert back to mgz
    for f in [fs_brainmask_nii, fs_wm_nii]:
        mgz = str(f).replace(".nii.gz", ".mgz")
        MRIConvert(in_file=str(f), out_file=mgz, out_type="mgz").run()

    return fs_brainmask_nii, fs_wm_nii


def stage_backup_fs_surfaces(paths: Paths) -> None:
    surfs = ["white", "pial", "smoothwm", "inflated"]
    hemis = ["lh", "rh"]
    for s in surfs:
        for h in hemis:
            src = paths.fs_path / "surf" / f"{h}.{s}"
            dst = paths.fs_path / "surf" / f"{h}.{s}.FS-orig"
            if src.exists() and not dst.exists():
                shutil.copyfile(src, dst)


def stage_copy_to_fiducial(paths: Paths, sub: str, sessions: Sessions) -> None:
    mapping = {
        f"{sub}_{sessions.anat_ses}_T1w2w.nii.gz": paths.fs_path / "mri" / "T12.nii.gz",
        f"{sub}_{sessions.anat_ses}_T2w_brainmask.nii.gz": paths.fs_path / "mri" / "T2_brain_mask.nii.gz",
        f"{sub}_{sessions.anat_ses}_T2w_brain.nii.gz": paths.fs_path / "mri" / "T2_brain.nii.gz",
        f"{sub}_{sessions.anat_ses}_T1w_FS.nii.gz": paths.fs_path / "mri" / "T1.nii.gz",
    }
    for out_name, src in mapping.items():
        dst = paths.fiducial_path / out_name
        if Path(src).exists():
            if dst.exists():
                logging.info(f"Skip copy to fiducial (exists): {dst}")
            else:
                shutil.copy(src, dst)


def stage_mask_crop_resample_epi_space(paths: Paths, sub: str, sessions: Sessions, cfg: Dict) -> List[Path]:
    # Inputs to prepare to EPI spaces
    inputs = [
        paths.fiducial_path / f"{sub}_{sessions.anat_ses}_T2w_brainmask.nii.gz",
        paths.fiducial_path / f"{sub}_{sessions.anat_ses}_T2w_brain.nii.gz",
        paths.fiducial_path / f"{sub}_{sessions.anat_ses}_T1w2w.nii.gz",
        paths.fiducial_path / f"{sub}_{sessions.anat_ses}_T1w_FS.nii.gz",
        paths.fiducial_path / f"{sub}_{sessions.aot_ses}_acq-ALL_part-mag_T1map_fiducial-rigid.nii.gz",
        paths.fiducial_path / f"{sub}_{sessions.aot_ses}_acq-ALL_part-mag_inv-2_UNIT1_fiducial-rigid.nii.gz",
        paths.fiducial_path / f"{sub}_{sessions.aot_ses}_acq-ALL_part-mag_T1w_fiducial-rigid.nii.gz",
        paths.fiducial_path / f"{sub}_{sessions.aot_ses}_acq-3DTSEALL_T2w_fiducial-rigid.nii.gz",
        paths.fiducial_path / f"{sub}_FScortexGM_dil.nii.gz",
        paths.fiducial_path / f"{sub}_FScortexGM_sm.nii.gz",
        paths.fiducial_path / f"{sub}_FScortexGM.nii.gz",
    ]

    results: List[Path] = []

    res_key = cfg["epi"]["preproc_resolution"]
    resolution = cfg["epi"][res_key]

    out_dir = paths.fiducial_path / ("epi_" + str(resolution[0]) + "mm")
    out_dir.mkdir(exist_ok=True, parents=True)
    for f in inputs:
        if not f.exists():
            # Skip missing inputs
            continue
        final_out = out_dir / f"{f.name.replace('.nii.gz','')}_T2BM_crop_resampled.nii.gz"
        if final_out.exists():
            logging.info(f"Skip EPI-space prep (exists): {final_out}")
            outp = final_out
        else:
            outp = mask_crop_resample(
                orig_file=f,
                mask_file=paths.fiducial_path / f"{sub}_{sessions.anat_ses}_T2w_brainmask.nii.gz",
                resolution=tuple(resolution),
                out_dir=out_dir,
                mask_name="T2BM",
                orig_name=f.name.replace(".nii.gz", ""),
                plot=False,
            )
        results.append(outp)
    return results


# --------------------
# main
# --------------------


def main(
    sub: str = "sub-004",
    config_path: Optional[str] = "/tank/zhangs/AOT_code_repos/branches/preprocessing/config.yml",
    fs_base: Optional[str] = None,
    threads: int = 32,
    auto_mask_pipeline: bool = True,
    log_dir: Optional[str] = None,
    t2_sinus_threshold: Optional[float] = 50.0,
    reuse_fs_only: bool = False,
):
    """Run the pipeline for a single subject.

    Parameters
    - sub: subject ID (e.g., 'sub-004')
    - config_path: path to config.yml; defaults to parent of CWD
    - fs_base: FreeSurfer SUBJECTS_DIR base; subject folder will be fs_base/sub
    - run_heavy: run registration steps (True) or just stage scaffolding/IO (False)
    - threads: threads for ANTs/Nipype nodes
    """
    sessions = Sessions()
    cfg = load_config(Path(config_path) if config_path else None)
    system_name = "spinoza"  # or read from env/arg
    sys_cfg = cfg["systems"][system_name]

    paths = define_paths(sub, sessions, data_path=Path(sys_cfg["bids_dir"]), fs_base=Path(fs_base) if fs_base else None, config=cfg)

    # Initialize logging
    default_log_dir = paths.mp2rage_output_path / "logs"
    log_path = setup_logging(Path(log_dir) if log_dir else default_log_dir, sub)
    logging.info(f"Subject: {sub} | Threads: {threads} | Auto-mask: {auto_mask_pipeline}")

    ensure_ants_in_path()

    if reuse_fs_only: 
        logging.info("Reuse existing FreeSurfer outputs: building fiducial space only.")

        # 1) FS mgz → NIfTI
        fs_t1, fs_t2, fs_bm, fs_wm = stage_convert_fs_mgz_to_nii(paths)

        # 2) Optional extra BET on FS T1/T2 (to get *_brain images if you need them)
        # BET does not work well for my 7t anatomies - instead use the freesurfer brain mask and binarize
        #fs_t1_brain, fs_t2_brain = stage_bet_brains(fs_t1, fs_t2, cfg["anat"])
        fs_t1_brain, fs_t2_brain = stage_binarize_brainmask(fs_t1, fs_t2, fs_bm, cfg["anat"])

        # 3) FS cortex masks from ribbon
        stage_fs_cortex_masks(paths, sub, cfg["anat"])

        # 4) Backup FS surfaces (optional)
        stage_backup_fs_surfaces(paths)

        # 5) Copy selected FS outputs to fiducial folder
        stage_copy_to_fiducial(paths, sub, sessions)

        # 6) Prepare EPI-space fiducial volumes
        stage_mask_crop_resample_epi_space(paths, sub, sessions, cfg)

        logging.info("Fiducial space construction from existing FreeSurfer outputs completed.")
        return
    
    # full pipeline continues here when reuse_fs_only is False
    # Stage 1: find inputs
    sevenT_T1ws, sevenT_T2ws = stage_find_sevenT_images(sub, sessions, paths)

    # Stage 2: resample to 0.5mm
    sevenT_T1ws05 = stage_resample_to_05mm(sevenT_T1ws, paths.output_temp_path, sessions.anat7T_ses)
    sevenT_T2ws05 = stage_resample_to_05mm(sevenT_T2ws, paths.output_temp_path, sessions.anat7T_ses)

    # Stage 3: rigid reg & average T1
    t1_avg = paths.fiducial_path / f"{sub}_{sessions.anat7T_ses}_T1w_first-rigid.nii.gz"
    stage_rigid_register_and_average_T1(sevenT_T1ws05, t1_avg, threads=threads)

    # Stage 4: rigid reg T2 to T1avg and average
    t2_avg = paths.fiducial_path / f"{sub}_{sessions.anat7T_ses}_T2w_first-rigid.nii.gz"
    if sevenT_T2ws05:
        stage_register_T2_to_T1avg_and_average(sevenT_T2ws05, t1_avg, t2_avg, threads=threads)

    # Stage 5: clip/rescale
    t1_clip, t2_clip = stage_clip_rescale(paths.fiducial_path, sub, sessions)

    # Stage 6: recon-all command
    _ = stage_build_recon_all_command(sub, t1_clip, t2_clip, paths.fs_path.parent)

    # If FS outputs are missing, run recon-all automatically
    if not (paths.fs_path / "mri" / "T1.mgz").exists():
        stage_run_recon_all_initial(sub, t1_clip, t2_clip, paths.fs_path.parent, threads=threads)

    # Stage 7: FS conversions
    fs_t1, fs_t2, fs_bm, fs_wm = stage_convert_fs_mgz_to_nii(paths)

    # Stage 8: BET
    fs_t1_brain, fs_t2_brain = stage_bet_brains(fs_t1, fs_t2, cfg["anat"])  # type: ignore[index]

    tentorium_mask = paths.fs_path / "mri" / "tentorium-dura.nii.gz"
    # If tentorium/dura mask not present, just proceed silently

    # Stage 9: Register FS T2 brain to MNI and copy outputs
    mni_t2 = paths.sinus_atlas_folder / cfg["anat"]["atlas_MNI_T2w_file"]  # type: ignore[index]
    if Path(fs_t2_brain).exists():
        stage_register_fsT2brain_to_MNI(fs_t2_brain, mni_t2, threads=threads)
        stage_copy_MNI_outputs(paths, sub, fs_t2_brain)

    # Stage 10: Apply sinus mask back to FS space
    sinus_atlas_mask_in_MNI = paths.sinus_atlas_folder / cfg["anat"]["sinus_MNI_mask_file"]  # type: ignore[index]
    sinus_mask_fs = stage_apply_sinus_mask(sinus_atlas_mask_in_MNI, fs_t2_brain)

    # Stage 11: T1/T2 ratio in FS space
    stage_compute_T1_over_T2(fs_t1, fs_t2)

    # Stage 12: FS cortex masks from ribbon
    stage_fs_cortex_masks(paths, sub, cfg["anat"])  # type: ignore[index]

    # Stage 13: Mask FS brainmask/wm using T2-based sinus mask
    anat_cfg_block: Dict = cfg["anat"]  # type: ignore[index]
    sub_key_dash = sub
    sub_key_underscore = sub.replace("-", "_")
    resolved_thresh: Optional[float] = t2_sinus_threshold
    used_key = None
    if resolved_thresh is None:
        for k in [sub_key_dash, sub_key_underscore, "default", "defaults"]:
            if isinstance(anat_cfg_block.get(k), dict) and "T2_sinus_threshold" in anat_cfg_block[k]:
                resolved_thresh = anat_cfg_block[k]["T2_sinus_threshold"]
                used_key = k
                break
    if resolved_thresh is None:
        available = [kk for kk, vv in anat_cfg_block.items() if isinstance(vv, dict) and "T2_sinus_threshold" in vv]
        msg = (
            "No T2_sinus_threshold found in config and no CLI override provided. "
            f"Tried keys: {sub_key_dash}, {sub_key_underscore}, default, defaults. Available: {available}. "
            "Cannot proceed without T2-based sinus masking threshold."
        )
        logging.error(msg)
        raise RuntimeError(msg)
    else:
        if used_key is not None:
            logging.info(f"Using T2_sinus_threshold={resolved_thresh} from cfg['anat']['{used_key}']")
        else:
            logging.info(f"Using T2_sinus_threshold override from CLI: {resolved_thresh}")
        stage_sinus_and_mask_fs_volumes(fs_t2, sinus_mask_fs, fs_bm, fs_wm, sub_specific_threshold=resolved_thresh)

    # If tentorium/dura mask exists, apply it as an extra safety step and automatically rerun recon-all autorecon2/3
    if tentorium_mask.exists():
        for f in ["brainmask", "wm"]:
            nii_path = paths.fs_path / "mri" / f"{f}.nii.gz"
            if nii_path.exists():
                mask_and_move_sinus(
                    orig_file=nii_path,
                    mask_file=tentorium_mask,
                    mask_name="tentorium-dura",
                    orig_name="FS-T2auto",
                    out_dir=paths.fs_path / "mri",
                )
                # convert back to mgz
                MRIConvert(in_file=str(nii_path), out_file=str(nii_path).replace(".nii.gz", ".mgz"), out_type="mgz").run()
        stage_run_recon_all_autorecon23(sub, paths.fs_path.parent, threads=threads)
    # If tentorium mask does not exist but user requested auto pipeline, continue by running autorecon2/3
    elif auto_mask_pipeline:
        logging.info("Auto-mask pipeline: running recon-all autorecon2/3 without manual tentorium-dura mask.")
        stage_run_recon_all_autorecon23(sub, paths.fs_path.parent, threads=threads)

    # Stage 14: Backup FS surfaces
    stage_backup_fs_surfaces(paths)

    # Stage 15: Copy select outputs to fiducial folder
    stage_copy_to_fiducial(paths, sub, sessions)

    # Stage 16: Prepare EPI spaces
    stage_mask_crop_resample_epi_space(paths, sub, sessions, cfg)

    logging.info("Pipeline completed.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="3T anatomy processing pipeline")
    parser.add_argument("--sub", type=str, default="sub-004", help="Subject ID, e.g., sub-004")
    parser.add_argument("--config", type=str, default="/data1/projects/dumoulinlab/Lab_members/Bloem/programs/AOT/fmri_preprocessing/config.yml", help="Path to config.yml")
    parser.add_argument("--fs-base", type=str, default=None, help="FreeSurfer SUBJECTS_DIR base (parent of subject directory)")
    parser.add_argument("--n-cpus", type=int, default=32, help="Threads for ANTs/Nipype")
    parser.add_argument("--auto-mask-pipeline", default=True, action="store_true", help="Proceed without manual tentorium/dura mask and still run recon-all autorecon2/3")
    parser.add_argument("--log-dir", type=str, default=None, help="Directory to write log files. Defaults to derivatives/<fiducial_source_folder>/<sub>/logs")
    parser.add_argument("--reuse-fs-only", action="store_true", help="Reuse existing FreeSurfer subject; build fiducial/EPI outputs only.")

    args = parser.parse_args()
    main(
        sub=args.sub,
        config_path=args.config,
        fs_base=args.fs_base,
        threads=args.n_cpus,
        auto_mask_pipeline=bool(args.auto_mask_pipeline),
        log_dir=args.log_dir,
        reuse_fs_only=bool(args.reuse_fs_only),
    )
