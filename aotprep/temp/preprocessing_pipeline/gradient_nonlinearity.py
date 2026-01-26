#!/usr/bin/env python3
"""
End-to-end gradient nonlinearity pipeline for one subject/session.

Given sub and ses, this script will:
  1) Run MATLAB gradient_unwarp to generate FSL warpfields
  2) Convert the FSL warpfield to ITK displacement using wb_command
  3) Apply the ITK displacement to all EPI and BOLD files in the session using ANTs

Defaults mirror the notebook paths. Adjust via environment variables or by editing constants.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
import tempfile
from typing import Dict, Optional
import shutil
import yaml
import nibabel as nib
import numpy as np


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

#read configurations if needed, e.g.:
config_path = "/data1/projects/dumoulinlab/Lab_members/Bloem/programs/AOT/fmri_preprocessing/config.yml"
cfg = load_config(Path(config_path) if config_path else None)


BIDS_DIR = Path(cfg.get('systems', {}).get('spinoza', {}).get('bids_dir'))
GNL_DIR = Path(cfg.get('systems', {}).get('spinoza', {}).get('gnl_dir'))
MATLAB_MODULE_DEFAULT = os.environ.get("MATLAB_MODULE", "matlab/R2021b")


def run_shell(cmd: str) -> None:
	subprocess.run(cmd, shell=True, check=True)


def run_matlab_unwarp(sub: str, ses: str, run_str: str = "run-1", scanner: str = "SPINOZA_7T") -> None:
	"""Invoke MATLAB gradient_unwarp via a temporary .m script using matlab -batch run('file').

	Parameters
	- sub: BIDS subject folder name, e.g. 'sub-004'
	- ses: BIDS session folder name, e.g. 'ses-01' or 'ses-pRF'
	- run_str: run identifier used in constructing the distorted filename
	- scanner: scanner name for gradient_unwarp
	"""
	# Determine task label based on session: if pRF session, use task-pRF; otherwise task-AOT
	# Expect ses like 'ses-01' or 'ses-pRF'
	ses_label = ses.split('-', 1)[-1] if ses.startswith('ses-') else ses
	task_label = "locUnc"
	matlab_script = f"""
try
	addpath(genpath('/data1/projects/dumoulinlab/Lab_members/Bloem/programs/dicm2nii/'))
	addpath(genpath('/data1/projects/dumoulinlab/Lab_members/Bloem/programs/philips-gradunwarp-matlab/src'))
	addpath(genpath('/packages/freesurfer/7.4.1'))

	bids_dir = '{BIDS_DIR.as_posix()}';
	op_dir = '{GNL_DIR.as_posix()}';

	sub = '{sub}';
	ses = '{ses}';
	run_str = '{run_str}';
	
	filename_distorted = fullfile(bids_dir, sub, ses, 'func', [sub, '_', ses, '_task-{task_label}_', run_str, '_bold.nii.gz']);

	op_dir_ses = fullfile(op_dir, sub, ses, 'func');
	if ~exist(op_dir_ses, 'dir'), mkdir(op_dir_ses); end

	[nii_unwarped, nii_displacement] = gradient_unwarp(filename_distorted, 'SPINOZA_7T', false, op_dir_ses);

	%-- replace the saved file - problem with header?
    mri = MRIread(filename_distorted);
    [input_dir,name] = fileparts(filename_distorted);
    name = name(1:end-4); %remove .nii
    ext = '.nii.gz';
    temp_warpfile = fullfile(op_dir_ses, strcat(name, '_warp', ext));

    mri.vol = nii_displacement.img;
    mri.nframes = size(nii_displacement.img,4); 
    MRIwrite(mri, temp_warpfile);

catch ME
	disp(getReport(ME,'extended','hyperlinks','off'));
	exit(1);
end
"""

	with tempfile.TemporaryDirectory() as td:
		mfile = Path(td) / "gnl_run.m"
		mfile.write_text(matlab_script)
		# Wrap with bash -lc so 'module' is available
		log_file = '/data1/projects/dumoulinlab/Lab_members/Bloem/projects/SpatialUncertainty/derivatives/grad_nlin/matlab_output.log'
		cmd = (
			f"/usr/bin/env bash -lc \"module load {MATLAB_MODULE_DEFAULT} "
			f"&& matlab -batch \\\"run('{mfile.as_posix()}')\\\" "
			f">> {log_file} 2>&1\""
		)
		run_shell(cmd)


def convert_warp_to_itk(sub: str, ses: str) -> Path:
	"""Convert the first FSL warpfield in the session to ITK using the first BOLD as reference.

	Returns path to the ITK file.
	"""
	warp_dir = GNL_DIR / sub / ses / "func"
	func_dir = BIDS_DIR / sub / ses / "func"

	wf_list = sorted(warp_dir.glob("*_warp.nii.gz"))
	if not wf_list:
		raise FileNotFoundError(f"No FSL warp found in {warp_dir}")
	wf = wf_list[0]

	bold_list = sorted(func_dir.glob("*run-1_*bold.nii.gz"))
	if not bold_list:
		raise FileNotFoundError(f"No BOLD found in {func_dir}")
	bold0 = bold_list[0]

	itk_out = Path(str(wf).replace("_warp.nii.gz", "_warp-itk.nii.gz"))
	itk_out.parent.mkdir(parents=True, exist_ok=True)

	if not itk_out.exists():
		cmd = [
			"/data1/projects/dumoulinlab/Lab_members/Bloem/programs/workbench-linux64-v2.1.0/workbench/bin_linux64/wb_command",
			"-convert-warpfield",
			"-from-fnirt",
			str(wf),
			str(bold0),
			"-to-itk",
			str(itk_out),
		]
		subprocess.run(cmd, check=True)
	return itk_out


def ants_apply_transform_4d(in_file: Path, itk_file: Path, out_file: Path) -> None:
	out_file.parent.mkdir(parents=True, exist_ok=True)
	cmd = [
		"antsApplyTransforms",
		"-d", "3",
		"-n", "LanczosWindowedSinc",
		"-i", str(in_file),
		"-t", str(itk_file),
		"-r", str(in_file),
		"-o", str(out_file),
	]
	subprocess.run(cmd, check=True)


def apply_itk_to_session(sub: str, ses: str) -> None:
	"""Apply ITK to all EPI and BOLD files in the session."""
	func_dir = BIDS_DIR / sub / ses / "func"
	fmap_dir = BIDS_DIR / sub / ses / "fmap"
	out_func_dir = GNL_DIR / sub / ses / "func"
	out_fmap_dir = GNL_DIR / sub / ses / "fmap"

	itk_list = sorted(out_func_dir.glob("*_warp-itk.nii.gz"))
	if not itk_list:
		raise FileNotFoundError(f"No ITK warp found in {out_func_dir}")
	itk = itk_list[0]

	bold_files = sorted(func_dir.glob("*run-*_bold.nii.gz"))
	
	# my protocol does not have opposite phase encoding fieldmaps. 
	# Rename epi to include dir-AP and use the last TRs of bold to create dir-PA
	epi_files = sorted(fmap_dir.glob("*_epi.nii.gz"))
	if not any("dir-" in f.name or "_AP" in f.name for f in epi_files):
		for ef in epi_files:
			name = ef.name.replace(".nii.gz", "")       # e.g. sub-006_..._run-02_epi
			run_part = [p for p in name.split("_") if p.startswith("run-")][0]
			run_id = run_part.split("run-")[-1]         # "02"
			new_name = ef.name.replace(f"_run-{run_id}_epi.nii.gz", f"_dir-AP_run-{run_id}_epi.nii.gz")
			new_path = fmap_dir / new_name
			subprocess.run(["cp", str(ef), str(new_path)], check=True)

	PA_files = sorted(fmap_dir.glob("*dir-PA_run-*_epi.nii.gz"))
	if not PA_files:
		create_PA_fieldmaps(func_dir, fmap_dir)
     
	PA_files = sorted(fmap_dir.glob("*dir-PA_run-*_epi.nii.gz"))
	AP_files = sorted(fmap_dir.glob("*dir-AP_run-*_epi.nii.gz"))

	# ensure same number of files in both directions
	if len(PA_files) != len(AP_files):
		raise ValueError(
        f"Mismatch in AP/PA files: {len(AP_files)} AP vs {len(PA_files)} PA in {fmap_dir}"
    )

	epi_files = sorted(fmap_dir.glob("*dir-*_run-*_epi.nii.gz"))
	out_func_dir.mkdir(parents=True, exist_ok=True)
	out_fmap_dir.mkdir(parents=True, exist_ok=True)

	for ef in epi_files:
		out_path = out_fmap_dir / ef.name.replace(".nii.gz", "_itk-unwarped.nii.gz")		
		print(f"Unwarping EPI: {ef.name} -> {out_path.name}")
		vol_files = disassemble_4d_to_3d(ef, out_fmap_dir)

		# loop over volumes
		warped_vols = []

		for vf in vol_files:
			out_vf = vf.with_name(vf.name.replace(".nii.gz", "_unwarp.nii.gz"))
			ants_apply_transform_4d(vf, itk, out_vf)
			warped_vols.append(out_vf)

		assemble_3d_to_4d_nib(warped_vols, ef, out_path)  # for EPI
		# assemble_3d_to_4d(warped_vols, out_path)

	for bf in bold_files:
		out_path = out_func_dir / bf.name.replace(".nii.gz", "_itk-unwarped.nii.gz")
		print(f"Unwarping BOLD: {bf.name} -> {out_path.name}")
		vol_files = disassemble_4d_to_3d(bf, out_func_dir)

		# loop over volumes
		warped_vols = []
		for vf in vol_files:
			out_vf = vf.with_name(vf.name.replace(".nii.gz", "_unwarp.nii.gz"))
			ants_apply_transform_4d(vf, itk, out_vf)
			warped_vols.append(out_vf)

		assemble_3d_to_4d_nib(warped_vols, bf, out_path)
		# assemble_3d_to_4d(warped_vols, out_path)


def create_PA_fieldmaps(func_dir: Path, fmap_dir: Path) -> list[Path]:
    """
    Take the last 5 TRs of each BOLD run and create a PA dir fieldmap.
    """
    bold_files = sorted(func_dir.glob("*run-*_bold.nii.gz"))

    for bold in bold_files:
        # 1) get number of volumes
        ret = subprocess.run(
            ["fslval", str(bold), "dim4"],
            check=True,
            capture_output=True,
            text=True,
        )
        nvol = int(ret.stdout.strip())

        # 2) extract last 5 TRs to a temp folder
        tmp_dir = func_dir / "last5TRs"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        last5 = tmp_dir / bold.name.replace("_bold.nii.gz", "_bold_last5TRs.nii.gz")
        tmin = nvol - 5
        subprocess.run(
            ["fslroi", str(bold), str(last5), str(tmin), "5"],
            check=True,
        )
        
        # 3) move PA fmap
        name = bold.name.replace(".nii.gz", "") 
        run_part = [p for p in name.split("_") if p.startswith("run-")][0]
        run_id = run_part.split("run-")[-1]
        new_name = bold.name.replace(f"_run-{run_id}_bold.nii.gz", f"_dir-PA_run-{run_id}_epi.nii.gz")
        pa_fmap = fmap_dir / new_name
        shutil.copy(str(last5), str(pa_fmap)) 

def disassemble_4d_to_3d(in_file: Path, out_root: Path) -> list[Path]:
    """
    Split a 4D NIfTI into 3D volumes using ANTs ImageMath.
    Returns a sorted list of 3D volume paths.
    """
    # temp folder: e.g. /.../func/_tmp_vols_run-1
    tmp_dir = out_root / f"tmp_vols_{in_file.name.replace('.nii.gz', '')}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # base name pattern for 3D volumes
    out_pattern = tmp_dir / (in_file.name.replace(".nii.gz", "_t"))

    # ImageMath TimeSeriesDisassemble
    cmd = [
        "ImageMath",
        "4",                          # image dimension (4D input)
        str(out_pattern) + ".nii.gz",             # output pattern
        "TimeSeriesDisassemble",
        str(in_file),
    ]
    subprocess.run(cmd, check=True)

    # collect 3D files
    vol_files = sorted(tmp_dir.glob(in_file.name.replace(".nii.gz", "_t*.nii.gz")))
    return vol_files

def assemble_3d_to_4d_nib(warped_vols, ref_file: Path, out_4d: Path) -> None:
	ref_img = nib.load(str(ref_file))
	imgs = [nib.load(v).get_fdata() for v in warped_vols]
	data = np.stack(imgs, axis=3)

	img4d = nib.Nifti1Image(data,
						 ref_img.affine,
						 ref_img.header)
	nib.save(img4d, str(out_4d))

def assemble_3d_to_4d(warped_vols, out_4d):
    cmd = [
        "ImageMath",
        "4",
        str(out_4d),
        "TimeSeriesAssemble",
        "1", "0",  # time spacing, time origin
        *[str(v) for v in warped_vols],
    ]
    subprocess.run(cmd, check=True)

def _normalize_ses_label(ses_input: str) -> str:
	"""Normalize various ses inputs to a BIDS session folder name 'ses-<label>'.

	Examples:
	- '1' -> 'ses-01'
	- '01' -> 'ses-01'
	- 'pRF' -> 'ses-pRF'
	- 'ses-01' -> 'ses-01'
	- 'ses-pRF' -> 'ses-pRF'
	"""
	s = str(ses_input).strip()
	if s.startswith('ses-'):
		return s
	# purely digits -> zero-pad 2
	if s.isdigit():
		return f"ses-{int(s):02d}"
	return f"ses-{s}"


def pipeline(sub: str, ses_input: str) -> None:
	ses = _normalize_ses_label(ses_input)
	print(f"[1/3] Running MATLAB gradient_unwarp for {sub} {ses}...")
	#run_matlab_unwarp(sub=sub, ses=ses)

	print(f"[2/3] Converting FSL warpfield to ITK for {sub} {ses}...")
	itk_path = convert_warp_to_itk(sub, ses)
	print(f"ITK warp: {itk_path}")

	print(f"[3/3] Applying ITK warp to EPI and BOLD for {sub} {ses}...")
	apply_itk_to_session(sub, ses)
	print("Done.")


def parse_args() -> argparse.Namespace:
	ap = argparse.ArgumentParser(description="End-to-end gradient nonlinearity pipeline for one subject/session")
	ap.add_argument("--sub", type=str, required=True, help="Subject label (e.g., sub-001)")
	ap.add_argument(
		"--ses",
		type=str,
		required=True,
		help="Session label: number or string (e.g., 1, 01, pRF, ses-01, ses-pRF)",
	)
	return ap.parse_args()


def main() -> int:
	args = parse_args()
	try:
		pipeline(args.sub, args.ses)
	except subprocess.CalledProcessError as cpe:
		print(f"Command failed with return code {cpe.returncode}")
		return cpe.returncode or 1
	except Exception as e:
		print(f"Error: {e}")
		return 1
	return 0


if __name__ == "__main__":
	sys.exit(main())

