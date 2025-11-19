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

import yaml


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

# You need to replace 'some_config_library' with the actual library name


config_path = "/tank/zhangs/AOT_code_repos/branches/preprocessing/aotprep/temp/preprocessing_pipeline/myconfig.yml"
cfg = load_config(Path(config_path) if config_path else None)

#read configurations if needed, e.g.:
BIDS_DIR = Path(cfg.get('systems', {}).get('node230', {}).get('bids_dir'))
GNL_DIR = Path(cfg.get('systems', {}).get('node230', {}).get('gnl_dir'))
MATLAB_MODULE_DEFAULT = os.environ.get("MATLAB_MODULE", "matlab/R2020a")


def run_shell(cmd: str) -> None:
	subprocess.run(cmd, shell=True, check=True)


def run_matlab_unwarp(sub: str, ses: str, run_str: str = "run-01", scanner: str = "SPINOZA_7T") -> None:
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
	task_label = 'pRF' if ses_label.lower() == 'prf' else 'AOT'
	matlab_script = f"""
try
	addpath(genpath('/tank/tkn219/projects/dicm2nii/'));
	addpath(genpath('/tank/tkn219/projects/philips-gradunwarp-matlab/src'));
	addpath(genpath('/tank/shared/software/freesurfer'));

	bids_dir = '{BIDS_DIR.as_posix()}';
	op_dir = '{GNL_DIR.as_posix()}';

	sub = '{sub}';
	ses = '{ses}';
	run_str = '{run_str}';
	filename_distorted = fullfile(bids_dir, sub, ses, 'func', [sub, '_', ses, '_task-{task_label}_rec-nordic_', run_str, '_part-mag_bold.nii.gz']);

	op_dir_ses = fullfile(op_dir, sub, ses, 'func');
	if ~exist(op_dir_ses, 'dir'), mkdir(op_dir_ses); end
	nii_unwarped = gradient_unwarp(filename_distorted, '{scanner}', false, op_dir_ses);
catch ME
	disp(getReport(ME,'extended','hyperlinks','off'));
	exit(1);
end
"""

	with tempfile.TemporaryDirectory() as td:
		mfile = Path(td) / "gnl_run.m"
		mfile.write_text(matlab_script)
		# Wrap with bash -lc so 'module' is available
		cmd = (
			f"/usr/bin/env bash -lc \"module load {MATLAB_MODULE_DEFAULT} "
			f"&& matlab -batch \\\"run('{mfile.as_posix()}')\\\"\""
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

	bold_list = sorted(func_dir.glob("*rec-nordicstc_run-*_part-mag_bold.nii.gz"))
	if not bold_list:
		raise FileNotFoundError(f"No BOLD found in {func_dir}")
	bold0 = bold_list[0]

	itk_out = Path(str(wf).replace("_warp.nii.gz", "_warp-itk.nii.gz"))
	itk_out.parent.mkdir(parents=True, exist_ok=True)

	cmd = [
		"wb_command",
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
		"-d",
		"4",
		"-n",
		"LanczosWindowedSinc",
		"-i",
		str(in_file),
		"-t",
		str(itk_file),
		"-r",
		str(in_file),
		"-o",
		str(out_file),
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

	bold_files = sorted(func_dir.glob("*rec-nordicstc_run-*_part-mag_bold.nii.gz"))
	epi_files = sorted(fmap_dir.glob("*acq-nordic_*_epi.nii.gz"))

	out_func_dir.mkdir(parents=True, exist_ok=True)
	out_fmap_dir.mkdir(parents=True, exist_ok=True)

	for ef in epi_files:
		out_path = out_fmap_dir / ef.name.replace(".nii.gz", "_itk-unwarped.nii.gz")
		print(f"Unwarping EPI: {ef.name} -> {out_path.name}")
		ants_apply_transform_4d(ef, itk, out_path)

	for bf in bold_files:
		out_path = out_func_dir / bf.name.replace(".nii.gz", "_itk-unwarped.nii.gz")
		print(f"Unwarping BOLD: {bf.name} -> {out_path.name}")
		ants_apply_transform_4d(bf, itk, out_path)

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


def pipeline(sub_num: int, ses_input: str) -> None:
	sub = f"sub-{sub_num:03d}"
	ses = _normalize_ses_label(ses_input)
	print(f"[1/3] Running MATLAB gradient_unwarp for {sub} {ses}...")
	run_matlab_unwarp(sub=sub, ses=ses)

	print(f"[2/3] Converting FSL warpfield to ITK for {sub} {ses}...")
	itk_path = convert_warp_to_itk(sub, ses)
	print(f"ITK warp: {itk_path}")

	print(f"[3/3] Applying ITK warp to EPI and BOLD for {sub} {ses}...")
	apply_itk_to_session(sub, ses)
	print("Done.")


def parse_args() -> argparse.Namespace:
	ap = argparse.ArgumentParser(description="End-to-end gradient nonlinearity pipeline for one subject/session")
	ap.add_argument("--sub", type=int, required=True, help="Subject number (e.g., 4)")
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

