import argparse
import shutil
import sys
import os
import logging
import pprint
import subprocess

from pathlib import Path
from yaml import safe_load
from datetime import datetime

import ants
from ants import (image_read,
                  resample_image,
                  get_mask,
                  fsl2antstransform,
                  write_transform,
                  apply_transforms)

from nipype.interfaces.ants import (
    N4BiasFieldCorrection,
    Registration,
    ApplyTransforms,
)
import nipype.pipeline as pe
import nipype.interfaces.fsl as fsl
from nipype.interfaces.utility import Function
import nipype.interfaces.io as nio
from nipype.interfaces.utility import IdentityInterface
import nipype.interfaces.utility as niu
from nipype.interfaces.utility import Merge
import nipype.interfaces.freesurfer.preprocess as fs

import nibabel as nb
import nitransforms as nt

from aotprep.sdc_wfs import *
from aotprep.reg_wfs import *
from aotprep.utils import *

from fireants.io import Image, BatchedImages
from fireants.registration.affine import AffineRegistration
from fireants.registration.rigid import RigidRegistration
from fireants.registration.syn import SyNRegistration
from fireants.interpolator import fireants_interpolator

class AOTSessionSpatialPreprocessing(object):
    """Class that takes a yaml config file and runs the preprocessing steps to calculate a spatial warp for every TR.
    the class is designed to be used with the gradient nonlinearity correction output as input.
    """

    def __init__(self,
                 config_file: Path,
                 subject: str = None,
                 session: str = None,
                 task: str = None,
                 n_cpus: int = None):
        """take config yaml and subject/session info"""
        self.config_file = config_file
        self.subject = subject
        self.session = session
        self.task = task
        self._load_config()
        self._detect_system()
        self._set_paths()
        self._set_logger()

        # override system_info['n_cpus'] if CLI provided
        if n_cpus is not None:
            self.system_info["n_cpus"] = n_cpus

        self.setup_se_func_files()
        self.create_block_files()

    def _load_config(self):
        """Load the yaml config file."""
        with open(self.config_file, 'r') as f:
            self.config = safe_load(f)
        self.sdc_config = self.config["sdc"]
        self.sdc_pars = self.sdc_config["parameters"]

    def _detect_system(self):
        """Detect which system from the URI."""
        uname = os.uname()
        for key, value in self.config['systems'].items():
            if key in uname.sysname+'_'+uname.nodename:
                self.system_info = value
                return
        raise ValueError(f"System {uname} not found in the config file.")

    def _set_paths(self):

        # set basic directories from system info
        self.bids_dir = Path(self.system_info['bids_dir'])
        self.gnl_dir = Path(self.system_info['gnl_dir'])
        self.derivatives_dir = Path(self.system_info['derivatives_dir'])
        # Force all temp work under preprocessing_temp directory (override system config)
        self.temp_dir = Path(self.system_info['temp_dir']) / "preprocessing_temp" #Path('/data1/projects/dumoulinlab/Lab_members/Bloem/programs/AOT/temp/preprocessing_temp')

        # getting the functional and fieldmap inputs from the gradient nonlinearity correction
        self.fmap_ip_dir = self.gnl_dir / self.subject / self.session / "fmap"
        self.anat_ip_dir = self.bids_dir / self.subject / self.session / "anat"
        self.func_ip_dir = self.gnl_dir / self.subject / self.session / "func"
        self.raw_func_ip_dir = self.bids_dir / self.subject / self.session / "func"

        self.fmap_temp_dir = self.temp_dir / self.subject / self.session / "fmap"
        self.anat_temp_dir = self.temp_dir / self.subject / self.session / "anat"
        self.func_temp_dir = self.temp_dir / self.subject / self.session / "func"

        self.output_dir = self.derivatives_dir / "aot_prep" / self.subject / self.session
        # Dedicated QA directory under derivatives outputs.
        self.qa_dir = self.output_dir / "qa"
        self.qa_log_dir = self.qa_dir / "logs"
        # Captured terminal output (stdout/stderr) goes here.
        self.terminal_log_dir = self.qa_log_dir / "runtime"
        # Persistent transforms root (configured per system).
        # This is where the pipeline stores all transforms needed to reproduce the final transform stage.
        self.transforms_dir = Path(self.system_info.get('transforms_dir', self.derivatives_dir / 'transforms'))
        self.ses_transform_dir = self.transforms_dir / self.subject / self.session

        self.fiducial_anatomy_dir = self.derivatives_dir / 'anat-7T' / self.subject / 'fiducial'
        self.freesurfer_dir = self.derivatives_dir / 'freesurfer'
        self.freesurfer_subject_dir = self.freesurfer_dir / self.subject
        self.epi_anatomy_dir = self.fiducial_anatomy_dir / ('epi' + str(self.config["epi"][self.config['epi']['preproc_resolution']][0]) + 'mm')
        self.mni_anatomy_dir = self.fiducial_anatomy_dir / 'mni'

        self.log_dir = self.derivatives_dir / 'logs' / self.subject / self.session
        self.log_file = self.log_dir / f"{self.subject}_{self.session}_aotprep.log"

        self.output_dir = self.derivatives_dir / "aot_prep" / self.subject / self.session
        # Dedicated QA directory under derivatives outputs.
        self.qa_dir = self.output_dir / "qa"
        self.qa_log_dir = self.qa_dir / "logs"
        # Captured terminal output (stdout/stderr) goes here.
        self.terminal_log_dir = self.qa_log_dir / "runtime"
        # Persistent transforms root (configured per system).
        # This is where the pipeline stores all transforms needed to reproduce the final transform stage.
        self.transforms_dir = Path(self.system_info.get('transforms_dir', self.derivatives_dir / 'transforms'))
        self.ses_transform_dir = self.transforms_dir / self.subject / self.session

        # Persistent transform store (BIDS-like layout under transforms_dir)
        # Goal: make final transform stage reproducible even if scratch temp is deleted.
        self.session_transform_dir = self.transforms_dir / self.subject / self.session
        self.session_transform_fmap_dir = self.session_transform_dir / 'fmap'
        self.session_transform_func_dir = self.session_transform_dir / 'func'
        self.session_transform_anat_dir = self.session_transform_dir / 'anat'
        self.session_transform_session_dir = self.session_transform_dir / 'session'


        for d in [
            self.func_temp_dir,
            self.fmap_temp_dir,
            self.anat_temp_dir,
            self.output_dir,
            self.qa_dir,
            self.qa_log_dir,
            self.terminal_log_dir,
            self.ses_transform_dir,
            self.log_dir,
        ]:
            if not d.exists():
                d.mkdir(parents=True, exist_ok=True)
        for d in [
            self.session_transform_fmap_dir,
            self.session_transform_func_dir,
            self.session_transform_anat_dir,
            self.session_transform_session_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)
        for d in ['anat', 'fmap', 'func']:
            if not (self.output_dir / d).exists():
                (self.output_dir / d).mkdir(parents=True, exist_ok=True)
        

        self.gnl_epi_file = self.gnl_dir / self.subject / self.session / "func" / f"{self.subject}_{self.session}_{self.task}_run-1_bold_warp-itk.nii.gz"
    
    # -----------------------------
    # Persistent transforms helpers
    # -----------------------------
    def _safe_copy(self, src: Path, dst: Path) -> None:
        """Copy a file to dst (creating parents)."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    def _stored_grad_nlin_tf(self) -> Path:
        return self.session_transform_session_dir / 'grad_nlin' / Path(self.gnl_epi_file).name

    def _ensure_grad_nlin_tf(self) -> Path:
        """Ensure session-level grad_nlin ITK warp is present in persistent store."""
        dst = self._stored_grad_nlin_tf()
        if dst.exists():
            return dst

        src = Path(self.gnl_epi_file)
        if not src.exists():
            gnl_func_dir = src.parent
            candidates = []
            try:
                if gnl_func_dir.exists():
                    candidates = sorted(
                        gnl_func_dir.glob(
                            f"{self.subject}_{self.session}_task-*_run-*_bold_warp-itk.nii.gz"
                        )
                    )
            except Exception:
                candidates = []
            raise FileNotFoundError(
                "Missing gradient-nonlinearity ITK warp. "
                f"Expected: {src}. "
                f"Searched dir: {gnl_func_dir}. "
                f"Found candidates (first 5): {candidates[:5]}"
            )

        self.logger.info(f"[transforms] Storing grad_nlin warp -> {dst}")
        self._safe_copy(src, dst)
        return dst

    def _stored_inplane2fiducial_tf(self) -> Path:
        return self.session_transform_anat_dir / f"{self.subject}_{self.session}_inplane2fiducial.txt"

    def _ensure_inplane2fiducial_tf(self) -> Path:
        """Ensure session-level inplane->fiducial ANTs transform exists in persistent store."""
        dst = self._stored_inplane2fiducial_tf()
        if dst.exists():
            return dst

        src_candidates = [
            self.output_dir / 'anat' / f"{self.subject}_{self.session}_inplane2fiducial.txt",
            self.ses_transform_dir / f"{self.subject}_{self.session}_inplane2fiducial.txt",
        ]
        for src in src_candidates:
            if src.exists():
                self.logger.info(f"[transforms] Storing inplane2fiducial -> {dst}")
                self._safe_copy(src, dst)
                return dst

        raise FileNotFoundError(
            "Missing required session-level inplane2fiducial transform. Expected one of: "
            + ", ".join(str(p) for p in src_candidates)
        )

    def _stored_topup_disp_field(self, block: str, se_ap_filename: str) -> Path:
        return self.session_transform_fmap_dir / block / 'topup' / 'initial_moving_transform' / se_ap_filename

    def _sync_topup_transforms_to_store(self) -> None:
        """Copy required topup/SDC transforms (block-level) into persistent store."""
        for block, files in self.sdc_block_files.items():
            src = (
                self.fmap_temp_dir
                / f'{block}'
                / 'topup'
                / 'initial_moving_transform'
                / files['fmap_se_AP_file'][0].name.replace('.nii.gz', '_mcf_mean_corrected_merged_field_disp.nii.gz')
            )
            dst = self._stored_topup_disp_field(block, src.name)
            if not dst.exists():
                if not src.exists():
                    raise FileNotFoundError(f"Missing topup initial_moving_transform (disp field): {src}")
                self.logger.info(f"[transforms] Storing topup disp field ({block}) -> {dst}")
                self._safe_copy(src, dst)

    def _stored_moco_dir(self) -> Path:
        return self.session_transform_func_dir / 'moco'

    def _sync_moco_transforms_to_store(self) -> None:
        """Copy motion-correction .mat transforms into persistent store."""
        src_dir = self.func_temp_dir / 'moco_transforms'
        if not src_dir.exists():
            raise FileNotFoundError(f"Missing moco transforms folder: {src_dir}")

        dst_dir = self._stored_moco_dir()
        dst_dir.mkdir(parents=True, exist_ok=True)

        mats = sorted(src_dir.glob('*.mat'))
        if not mats:
            raise FileNotFoundError(f"No MCFLIRT .mat files found in {src_dir}")

        copied = 0
        for mf in mats:
            # Ensure BIDS-like label for moco transforms: add desc-moco before suffix.
            # Example: *_bold_itk-unwarped_mcf_MAT_0000.mat -> *_desc-moco_bold_itk-unwarped_mcf_MAT_0000.mat
            dst_name = mf.name
            if '_desc-' not in dst_name and '_bold' in dst_name:
                dst_name = dst_name.replace('_bold', '_desc-moco_bold', 1)

            dst = dst_dir / dst_name
            if not dst.exists():
                self._safe_copy(mf, dst)
                copied += 1
        self.logger.info(f"[transforms] MCFLIRT mats stored: {copied} new files")

    def _stored_fireants_warp(self, raw_bold_filename: str) -> Path:
        # use config to see what registration to use:
        mode = self.config['reg']['fmap2inplane_transform']
        
        if mode == "rigid":
            suffix = "_warped_rigid_ants.txt"
        elif mode == "affine":
            suffix = "_warped_affine_ants.txt"
        elif mode == "syn":
            suffix = "_warped_ants-wf.nii.gz"
        
        return self.session_transform_func_dir / 'fireants' / raw_bold_filename.replace(
                '.nii.gz', suffix # modified check if works..
            )

    def _sync_fireants_transforms_to_store(self) -> None:
        """Copy per-run FireANTs warpfields into persistent store."""
        for block, files in self.sdc_block_files.items():
            for i, _ff in enumerate(files["func_files"]):
                src = (
                    self.fmap_temp_dir
                    / f'topup2gre_{block}_{i}'
                    / 'SE_to_inplane_image'
                    / 'ants.txt' # modified check if works
                )
                if not src.exists():
                    raise FileNotFoundError(f"Missing FireANTs warpfield: {src}")

                raw_in_file = self.raw_sdc_block_files[block]['func_files'][i]
                dst = self._stored_fireants_warp(Path(raw_in_file).name)
                if not dst.exists():
                    self.logger.info(f"[transforms] Storing FireANTs warp ({block} idx={i}) -> {dst}")
                    self._safe_copy(src, dst)

    def _preflight_transform_store(self) -> None:
        """Check that persistent store contains the required transforms for final stage."""
        missing: list[Path] = []

        # Session-level
        _ = self._ensure_inplane2fiducial_tf()
        _ = self._ensure_grad_nlin_tf()

        # Block/run-level
        for block, files in self.raw_sdc_block_files.items():
            se_name = self.sdc_block_files[block]['fmap_se_PA_file'][0].name.replace(
                '.nii.gz', '_mcf_mean_corrected_merged_field_disp.nii.gz'
            )
            topup_dst = self._stored_topup_disp_field(block, se_name)
            if not topup_dst.exists():
                missing.append(topup_dst)

            for in_file in files['func_files']:
                fw = self._stored_fireants_warp(Path(in_file).name)
                if not fw.exists():
                    missing.append(fw)

                moco_dir = self._stored_moco_dir()
                raw_name = Path(in_file).name
                desc_name = raw_name.replace('_bold', '_desc-moco_bold', 1) if '_bold' in raw_name else raw_name
                moco_0000_new = moco_dir / desc_name.replace('.nii.gz', '_itk-unwarped_mcf_MAT_0000.mat')
                moco_0000_old = moco_dir / raw_name.replace('.nii.gz', '_itk-unwarped_mcf_MAT_0000.mat')
                if not (moco_0000_new.exists() or moco_0000_old.exists()):
                    # Report the new expected filename (more BIDS-like) as the missing item.
                    missing.append(moco_0000_new)

        if missing:
            raise FileNotFoundError(
                "Persistent transforms missing for final transform stage. "
                "Run stages 'sdc' -> 'moco' -> 'sdc2inplane' and then 'transforms_save'. "
                f"Missing (first 10): {missing[:10]}"
            )

    def _transforms_save_done(self) -> bool:
        try:
            self._preflight_transform_store()
            return True
        except Exception:
            return False

    def run_transforms_save(self) -> None:
        """Persist all transforms needed by the final transform stage."""
        self.logger.info("[transforms_save] Syncing transforms into persistent store")
        self._ensure_inplane2fiducial_tf()
        self._ensure_grad_nlin_tf()
        self._sync_topup_transforms_to_store()
        self._sync_moco_transforms_to_store()
        self._sync_fireants_transforms_to_store()
        self._preflight_transform_store()

    def _select_gpu_with_most_free_memory(self) -> None:
        """Pick the GPU with the most free VRAM for the upcoming FireANTs stage.

        This sets `CUDA_VISIBLE_DEVICES` to a single GPU index, so downstream CUDA code
        (e.g. torch/fireants) uses that device.

        Safe no-op when:
          - CUDA_VISIBLE_DEVICES is already set
          - nvidia-smi is unavailable
          - parsing fails
        """
        existing = os.environ.get('CUDA_VISIBLE_DEVICES')
        if existing is not None and str(existing).strip() != "":
            # Respect user/job scheduler pinning.
            self.logger.info(f"CUDA_VISIBLE_DEVICES already set to '{existing}'. Not overriding GPU selection.")
            return

        try:
            # Free memory in MiB, one line per GPU.
            out = subprocess.check_output(
                [
                    'nvidia-smi',
                    '--query-gpu=memory.free',
                    '--format=csv,noheader,nounits',
                ],
                text=True,
            )
        except FileNotFoundError:
            self.logger.warning("nvidia-smi not found; cannot auto-select GPU. Proceeding with default device.")
            return
        except Exception as e:
            self.logger.warning(f"Failed to query GPUs via nvidia-smi ({e}); proceeding with default device.")
            return

        try:
            free_mib = [int(line.strip()) for line in out.splitlines() if line.strip()]
        except Exception as e:
            self.logger.warning(f"Could not parse nvidia-smi output for free VRAM ({e}); proceeding with default device.")
            return

        if not free_mib:
            self.logger.warning("nvidia-smi returned no GPUs; proceeding with default device.")
            return

        best_idx = max(range(len(free_mib)), key=lambda i: free_mib[i])
        os.environ['CUDA_DEVICE_ORDER'] = os.environ.get('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
        os.environ['CUDA_VISIBLE_DEVICES'] = str(best_idx)
        self.logger.info(f"Auto-selected GPU {best_idx} (free VRAM={free_mib[best_idx]} MiB): set CUDA_VISIBLE_DEVICES={best_idx}")

        # Best-effort: if torch is already imported/available, pin to device 0 (the only visible one).
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.set_device(0)
        except Exception:
            pass

    def _release_gpu_memory(self) -> None:
        """Best-effort GPU memory release.

        Intended to be called at the end of the se2gre stage to reduce peak VRAM
        pressure before later stages.
        """
        try:
            gc.collect()
        except Exception:
            pass

        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                # Helps with inter-process cached allocations in some setups.
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass
        except Exception:
            # No torch, or CUDA not available: nothing to do.
            return
        
    def _default_epi_space(self) -> str:
        """Return the configured EPI-space folder name (e.g. 'epi_1.25mm')."""
        epi_res = self.config["epi"][self.config["epi"]["preproc_resolution"]][0]
        return f"epi_{epi_res}mm"

    def _epi_space_from_resolution_name(self, resolution: Optional[str]) -> str:
        """Map a config resolution entry name to an EPI-space folder name.

        Args:
            resolution: Name of a resolution entry under cfg['epi'] (e.g.
                'high_resolution', 'medium_resolution', 'low_resolution',
                'super_low_resolution'). If None, uses cfg['epi']['preproc_resolution'].

        Returns:
            EPI-space folder name like 'epi_1.25mm'.
        """
        if resolution is None:
            return self._default_epi_space()

        epi_cfg = self.config.get('epi', {})
        if resolution not in epi_cfg:
            known = [k for k in epi_cfg.keys() if k.endswith('_resolution')]
            raise KeyError(
                f"Unknown epi resolution '{resolution}'. Expected a key under cfg['epi'] like one of: {known}."
            )

        res_entry = epi_cfg[resolution]
        if not isinstance(res_entry, (list, tuple)) or len(res_entry) < 1:
            raise ValueError(
                f"cfg['epi']['{resolution}'] must be a list/tuple like [1.25, 1.25, 1.25]; got: {res_entry!r}"
            )

        epi_res = res_entry[0]
        return f"epi_{epi_res}mm"
        
    def _set_logger(self):
        """Set up the logger."""

        # self._original_stdout = sys.stdout
        # self._original_stderr = sys.stderr

        if os.path.exists(self.log_file):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_file = f"{self.log_file}_{timestamp}"
            shutil.move(self.log_file, backup_file)

        # Configure the logger
        self.logger = logging.getLogger(self.log_file.name)  # Use unique name for the logger
        self.logger.setLevel(logging.DEBUG)

        # Clear existing handlers (useful if the class is reinitialized)
        if self.logger.hasHandlers():
            self.logger.handlers.clear()

        file_handler = logging.FileHandler(self.log_file, mode='a')
        console_handler = logging.StreamHandler(sys.stdout)

        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)

        ## to be used as:
        self.logger.info(f"Set up the logging to {self.log_file}.")
        self.logger.debug(f"System info: {pprint.pformat(self.system_info)}")

        # Stage logs root (for real-time per-stage logs)
        self.stage_logs_root = Path(self.system_info['temp_dir']) / "preprocessing_logs"
        self.stage_logs_root.mkdir(parents=True, exist_ok=True)

    def _stage_log_context(self, stage_name: str):
        """Context manager to attach a per-stage file handler that streams logs to the shared logs folder.

        Logs go to: temp_dir/preprocessing_logs/{subj}_{ses}_{stage}.log
        """
        class _StageLogCM:
            def __init__(inner_self, outer_self, stage_name):
                inner_self.outer_self = outer_self
                inner_self.stage_name = stage_name
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                inner_self.stage_log_path = outer_self.stage_logs_root / f"{outer_self.subject}_{outer_self.session}_{stage_name}.log"
                inner_self.handler = logging.FileHandler(inner_self.stage_log_path, mode='a')
                inner_self.handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))

            def __enter__(inner_self):
                inner_self.outer_self.logger.addHandler(inner_self.handler)
                inner_self.outer_self.logger.info(f"[stage:{inner_self.stage_name}] Logging to {inner_self.stage_log_path}")
                return inner_self

            def __exit__(inner_self, exc_type, exc_val, exc_tb):
                try:
                    if exc_type is not None:
                        inner_self.outer_self.logger.exception(f"[stage:{inner_self.stage_name}] Failed: {exc_val}")
                    inner_self.outer_self.logger.info(f"[stage:{inner_self.stage_name}] Finished")
                finally:
                    inner_self.outer_self.logger.removeHandler(inner_self.handler)
                    inner_self.handler.close()

        return _StageLogCM(self, stage_name)

    # -----------------------------
    # Stage completion checks
    # -----------------------------
    def _anat_done(self) -> bool:
        session_anat_gre_fn = self.inplane_anat_file.name.replace('.nii.gz', '_corrected.nii.gz')
        return (self.output_dir / 'anat' / session_anat_gre_fn).exists() ## THIS SHOULD CHECK IF THE FILE EXISTS IN THE TEMP FOLDER

    def _sdc_done(self) -> bool:
        try:
            expected = []
            for block, files in self.sdc_block_files.items():
                # After topup
                expected.append(self.fmap_temp_dir / f'{block}' / 'topup' / 'out_corrected' / files['fmap_se_AP_file'][0].name.replace('.nii.gz', '_mcf_mean_corrected_merged_corrected.nii.gz'))
            return all(p.exists() for p in expected)
        except Exception:
            return False

    def _moco_done(self) -> bool:
        try:
            expected = []
            for block, files in self.sdc_block_files.items():
                for ff in files["func_files"]:
                    expected.append(self.func_temp_dir / 'moco_mean_n4_imgs' / ff.name.replace('.nii.gz', '_mcf_mean_corrected.nii.gz'))
            return all(p.exists() for p in expected)
        except Exception:
            return False

    def _se2gre_done(self) -> bool:
        try:
            expected = []
            for block, files in self.sdc_block_files.items():
                for i, ff in enumerate(files["func_files"]):
                    expected.append(self.fmap_temp_dir / f'topup2gre_{block}_{i}' / 'SE_to_inplane_image' / 'transform_Warped.nii.gz')
            return all(p.exists() for p in expected)
        except Exception:
            return False

    def _transform_done(self, epi_space: str) -> bool:
        try:
            expected = []
            for block, files in self.raw_sdc_block_files.items():
                for in_file in files["func_files"]:
                    expected.append(self.output_dir / 'func' / Path(in_file).name.replace('.nii.gz', f'_space-{epi_space}.nii.gz'))
            return all(p.exists() for p in expected)
        except Exception:
            return False

    def _should_recompute_stage(self, stage_name: str, recompute: bool, recompute_stages: Optional[set[str]]) -> bool:
        """Return True if this stage should be forced to recompute.

        Notes:
            - When forced, we ignore the *_done() checks.
            - We do NOT delete existing outputs; we simply rerun the stage.
              Some outputs will be overwritten (same filenames), while others may accumulate.
        """
        if not recompute:
            return False
        if not recompute_stages:
            return True
        if stage_name in recompute_stages:
            return True
        # Convenience: allow specifying just "transform" to match any transform_* stage.
        if stage_name.startswith('transform_') and 'transform' in recompute_stages:
            return True
        return False

    def run_all_stages(self):
        """Run all stages in order with per-stage logging and skip if outputs already exist."""
        stages = [
            ("anat", self._anat_done, self.run_gre_anat_preprocessing),
            ("sdc", self._sdc_done, self.run_sdc),
            ("moco", self._moco_done, self.run_moco),
            ("se2gre", self._se2gre_done, self.run_sdc_coreg), ### NEEDS TO BE UPDATED
            ("transform_epi_1.7mm", lambda: self._transform_done('epi_1.7mm'), lambda: self.run_concatenate_and_transform(epi_space='epi_1.7mm')),
        ]

        for stage_name, done_check, runner in stages:
            with self._stage_log_context(stage_name):
                if done_check():
                    self.logger.info(f"[stage:{stage_name}] Outputs already exist. Skipping.")
                    continue
                self.logger.info(f"[stage:{stage_name}] Starting...")
                runner()

    #     self._redirect_stdout_and_logs()

    # def _redirect_stdout_and_logs(self):
    #     """Redirect both stdout and logs"""
    #     sys.stdout = self  # Redirect print statements
    #     sys.stderr = self  # Redirect errors to the same logger
    #     self._capture_all_logging()

    # def _capture_all_logging(self):
    #     """Capture logs from all Python modules and direct them to the class logger"""
    #     root_logger = logging.getLogger()
    #     root_logger.setLevel(logging.DEBUG)

    #     # Ensure existing handlers are cleared (avoid duplicates)
    #     if root_logger.hasHandlers():
    #         root_logger.handlers.clear()

    #     # Handler to send all logs to the logger
    #     class LogHandler(logging.Handler):
    #         def emit(inner_self, record):
    #             message = inner_self.format(record)
    #             self.logger.log(record.levelno, message)

    #     handler = LogHandler()
    #     handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    #     root_logger.addHandler(handler)

    # def write(self, message):
    #     """Redirect print() and stderr to the logger"""
    #     if message.strip():  # Avoid empty lines
    #         self.logger.info(message.strip())

    # def flush(self):
    #     """Flush method for compatibility with sys.stdout"""
    #     pass

    # def restore_stdout(self):
    #     """Restore the original standard output and error"""
    #     sys.stdout = self._original_stdout
    #     sys.stderr = self._original_stderr

    def setup_se_func_files(self, rec: str = "nordicstc"):
        # all relevant files for this session
        self.fmap_se_files = sorted(self.fmap_ip_dir.glob("*dir-*_epi_itk-unwarped.nii.gz"))

        self.func_files = sorted(self.func_ip_dir.glob("*_bold_itk-unwarped.nii.gz"))

        self.raw_func_files = sorted(self.raw_func_ip_dir.glob("*_bold.nii.gz"))
    
        self.inplane_anat_file = self.anat_ip_dir / f"{self.subject}_{self.session}_acq-GRE_inplaneT2.nii.gz"
        
        # I often don't have an inplane - in that case use the T2 instead
        if self.inplane_anat_file.is_file():
            self.logger.info(f"Loaded inplane: {self.inplane_anat_file}")
        else:           
            self.inplane_anat_file = self.anat_ip_dir / f"{self.subject}_{self.session}_t2_to_epi_inplaneT2.nii.gz"
            # don't redo if already exist
            if not self.inplane_anat_file.is_file():
                self.logger.info(f"Use T2 as inplane: {self.inplane_anat_file}")
                self.make_upsampled_epi()
                self.rigid_register_T2_to_epi()

            self.logger.info(f"Loaded inplane: {self.inplane_anat_file}")

        self.logger.debug(f"""Preprocessing with files: SE: {pprint.pformat(self.fmap_se_files)}, \n
                          BOLD: {pprint.pformat(self.func_files)}, \n
                          GRE-ANAT: {pprint.pformat(self.inplane_anat_file)}, \n
                          RAW-BOLD: {pprint.pformat(self.raw_func_files)}""")

    def create_block_files(self):
        """Automatically create the block files by pairing each functional run with its matching
        AP/PA fieldmap runs, based on the filename."""
        """Updated so that it can keep apart run-1 and run-10"""
        self.sdc_block_files = {}
        self.raw_sdc_block_files = {}

        def parse_task_run(name: str):
            task, run = None, None
            parts = name.split("_")
            for p in parts:
                if p.startswith("task-"):
                    task = p.split("task-")[1]
                if p.startswith("run-"):
                    try:
                        run = int(p.split("run-")[1].split("-")[0].split("_")[0])
                    except Exception:
                        pass
            return task, run

        def task_order(task: str) -> int:
            # lower number = earlier
            if task == "ringLoc":
                return 0
            if task == "locUnc":
                return 1
            return 2  # any other task after these

        # sort func files by (task priority, run number)
        sorted_funcs = sorted(self.func_files, key=lambda f: (
                task_order(parse_task_run(f.name)[0]),
                parse_task_run(f.name)[1] or 999,
            ),
        )

        #for block, r in 
        for block, func_f in enumerate(sorted_funcs, start=1):
            task, run = parse_task_run(func_f.name)
            
            func_tag = f"task-{task}_run-{run}_"
            AP_tag = f"task-{task}_dir-AP_run-{run}_"
            PA_tag = f"task-{task}_dir-PA_run-{run}_"

            # find matching SEs
            se_AP = [f for f in self.fmap_se_files if AP_tag in f.name]
            se_PA = [f for f in self.fmap_se_files if PA_tag in f.name]
            if not se_AP or not se_PA:
                self.logger.warning(
                    f"Skipping block {block} for {func_f.name}: missing SE AP/PA"
                )
                continue

            
            block_name = f"sdc_block_{block}"
            self.sdc_block_files[block_name] = {
                "fmap_se_AP_file": [se_AP[0]],
                "fmap_se_PA_file": [se_PA[0]],
                "func_files": [func_f],
            }

            # find matching raw func
            raw_func = [f for f in self.raw_func_files if func_tag in f.name]

            self.raw_sdc_block_files[block_name] = {
                "fmap_se_AP_file": [se_AP[0]],
                "fmap_se_PA_file": [se_PA[0]],
                "func_files": [raw_func[0]],
            }

        self.logger.debug(f"""Division into blocks: {pprint.pformat(self.sdc_block_files)}""")
        self.logger.debug(f"""Division into blocks: {pprint.pformat(self.raw_sdc_block_files)}""")

        # check if all files exist
        assert self.inplane_anat_file.exists(), f"File {self.inplane_anat_file} does not exist"
        for f in self.func_files:
            assert f.exists(), f"Functional File {f} does not exist"
        for f in self.fmap_se_files:
            assert f.exists(), f"Fmap File {f} does not exist"
        for f in self.raw_func_files:
            assert f.exists(), f"Raw Functional File {f} does not exist"

    def make_upsampled_epi(self):
        #1) take middle fmap file
        ap_files = [f for f in self.fmap_se_files if "AP" in f.name or "dir-AP" in f.name]
        mid = (len(ap_files) // 2) - 2 # subtract 2 to account for localizers coming first
        epi4d = ap_files[mid]

        #2) average across volumes
        mean_epi = self.fmap_ip_dir / epi4d.name.replace(".nii.gz", "_mean.nii.gz")
        cmd_mean = [
            "fslmaths", str(epi4d),
            "-Tmean", str(mean_epi)
        ]
        subprocess.run(cmd_mean, check=True)

        #3) upsample mean epi to 0.85mm iso
        up_epi = self.fmap_ip_dir / mean_epi.name.replace(".nii.gz", "_res-0.85.nii.gz")
        cmd_resample = [
            "ResampleImageBySpacing", "3",
            str(mean_epi), str(up_epi),
            "0.85", "0.85", "0.85", "0", "4"  # 4 = BSpline / high-order interp
        ]
        subprocess.run(cmd_resample, check=True)
        self.logger.info("Upsampled mean EPI with ResampleImageBySpacing")
    
    def rigid_register_T2_to_epi(self):
        moving = self.anat_ip_dir / f"{self.subject}_{self.session}_acq-3DTSE_anat-T2w.nii.gz"
        fixed_list = sorted(self.fmap_ip_dir.glob("*dir-AP_*_epi_itk-unwarped_mean_res-0.85.nii.gz"))
        fixed = fixed_list[0]

        out_prefix = self.anat_ip_dir / f"{self.subject}_{self.session}_t2_to_epi"
        warped_t2 = f"{out_prefix}_warped.nii.gz"

        cfg = self.sdc_config["ants_se2inplane_per_run"]["Rigid"]
        reg = Registration()
        reg.inputs.fixed_image = str(fixed)
        reg.inputs.moving_image = str(moving)
        reg.inputs.output_transform_prefix = str(out_prefix)
        reg.inputs.output_warped_image = warped_t2

        # Bulk-assign keys that match nipype interface names
        for key, val in cfg.items():
            if hasattr(reg.inputs, key):
                setattr(reg.inputs, key, val)

        self.logger.info("Running antsRegistration T2→EPI with cfg ants_se2inplane_per_run.Rigid")
        # run ants
        res = reg.run()

        # Composite transform T2→EPI (session) from antsRegistration
        xfm = res.outputs.composite_transform

        inplane_path = self.inplane_anat_file
        
        at = ApplyTransforms()
        at.inputs.dimension = cfg["dimension"]
        at.inputs.input_image = moving
        at.inputs.reference_image = fixed
        at.inputs.transforms = [xfm]
        at.inputs.interpolation = "LanczosWindowedSinc" #cfg["interpolation"]
        at.inputs.output_image = str(inplane_path)
        at.inputs.num_threads = cfg["num_threads"]
        self.logger.info(f"Applying T2→EPI transform to create inplane: {inplane_path}")
        # apply transform
        at.run()
        
    def run_gre_anat_preprocessing(self):
        """Run the preprocessing of the inplane anatomy. implements non-brainmasked output."""
        gre_prep_wf = create_inplane_anat_prep_workflow(
            name="inplane_anat_prep",
            bet_frac=self.sdc_pars["gre_bet_frac"],
            bet_robust=self.sdc_pars["gre_bet_robust"],
            bet_grad=self.sdc_pars["gre_bet_grad"],
        )
        # Ensure workflow runs under the shared temp dir
        gre_prep_wf.base_dir = str(self.anat_temp_dir)
        gre_prep_wf.inputs.inputspec.inplane_anat_file = self.inplane_anat_file
        gre_prep_wf.inputs.inputspec.output_directory = str(self.anat_temp_dir / "gre")
        gre_prep_wf.run()
        session_anat_gre_fn = self.inplane_anat_file.name.replace('.nii.gz', '_corrected.nii.gz')
        shutil.copyfile(self.anat_temp_dir / 'gre' / 'nu' / session_anat_gre_fn,
                        self.output_dir / 'anat' / session_anat_gre_fn)
        self.session_anat_gre = self.output_dir / 'anat' / session_anat_gre_fn
        self.logger.debug(f"GRE inplane anat processed; results in {self.session_anat_gre}")

    def run_sdc(self):
        # se_prep_wfs = []
        if not hasattr(self, 'session_anat_gre'):
            self.session_anat_gre = self.output_dir / 'anat' / self.inplane_anat_file.name.replace('.nii.gz', '_corrected.nii.gz')
        self.logger.debug(f"SDC calculations starting")

        # For each fieldmap scan: do moco, n4 bias correction, brain extraction and average across TRs
        output_niis = []
        for block, files in self.sdc_block_files.items():
            for pe_dir in ["AP", "PA"]:
                self.logger.info(f"SDC prep: Processing block {block} ({pe_dir})")
                se_prep_wf = create_se_fieldmap_oneblip_prep_workflow(
                    name=f"se_fieldmap_{pe_dir}_{block}",
                    bet_frac=self.sdc_pars["se_bet_frac"],
                    bet_robust=self.sdc_pars["se_bet_robust"],
                    bet_grad=self.sdc_pars["se_bet_grad"],
                )
                # Run under shared temp directory
                se_prep_wf.base_dir = str(self.fmap_temp_dir)
                se_prep_wf.inputs.inputspec.fieldmap_file = files[f'fmap_se_{pe_dir}_file'][0]
                se_prep_wf.inputs.inputspec.output_directory = str(self.fmap_temp_dir / (block + f'_{pe_dir}'))
                # se_prep_wfs.append(se_prep_wf)
                se_prep_wf.run('MultiProc', plugin_args={'n_procs': self.system_info['n_cpus']})
                output_niis.append(self.fmap_temp_dir / f'{block}_{pe_dir}' / 'nu_file' / files[f'fmap_se_{pe_dir}_file'][0].name.replace('.nii.gz', '_mcf_mean_corrected.nii.gz'))

        draw_images_niis(output_niis, out_dir=self.log_dir / 'se_prep_check')
        mp4_from_pngs(sorted(list((self.log_dir / 'se_prep_check').glob('*.png'))),
                output_mp4=self.log_dir / 'se_prep_check' / f'se_prep_check_{self.subject}_{self.session}.mp4')
        self.logger.info(f"Finished SE topup preparations. Checks in {self.log_dir / 'se_prep_check'}")

        # restart the output nifti list
        output_niis = []
        bold_pe = self.sdc_pars["pe_dir"]

        for block, files in self.sdc_block_files.items():
             
            # AP SE assumed 'y', PA SE assumed 'y-'
            fmap_images = [
                {"label": "AP", "file": files["fmap_se_AP_file"][0], "pe": "y"},
                {"label": "PA", "file": files["fmap_se_PA_file"][0], "pe": "y-"},
            ]

            # Order so first matches BOLD PE, second is opposite
            fmap_images_sorted = sorted(
                fmap_images,
                key=lambda d: d["pe"] != bold_pe
            )

            fmap_files_ordered = [
                (
                    str(self.fmap_temp_dir / f"{block}_{d['label']}" / "nu_file" / d["file"].name)
                    if d["file"].name.endswith("_mcf_mean_corrected.nii.gz")
                    else str(self.fmap_temp_dir / f"{block}_{d['label']}" / "nu_file" /
                            d["file"].name.replace(".nii.gz", "_mcf_mean_corrected.nii.gz"))
                )
                for d in fmap_images_sorted
            ]

            topup_wf = create_se_fieldmap_workflow(
                name=f"{block}_topup",
                bold_pe_dir=self.sdc_pars["pe_dir"],
                readout_time=self.sdc_pars["readout_time"]
            )
            # Run under shared temp directory
            topup_wf.base_dir = str(self.fmap_temp_dir)

            topup_wf.inputs.inputspec.fmap_files = fmap_files_ordered
            topup_wf.inputs.inputspec.masked_inplane_anat_file = self.session_anat_gre
            topup_wf.inputs.inputspec.output_directory = str(self.fmap_temp_dir / block / 'topup')
            self.logger.debug(f"SDC block {block} running on files {fmap_files_ordered}")

            topup_wf.run('MultiProc', plugin_args={'n_procs': self.system_info['n_cpus']})

            # visualize the corrected SE image that matches BOLD PE dir
            tmp_fmap = fmap_images_sorted[0]["file"] 
            output_niis.append(
                self.fmap_temp_dir / f'{block}' / 'topup' / 'out_corrected' / 
                tmp_fmap.name.replace('.nii.gz', '_mcf_mean_corrected_merged_corrected.nii.gz')
                )

        # take first TR to visualize images after topup
        output_niis_1 = [Path(str(opni).replace(".nii.gz", "_1.nii.gz")) for opni in output_niis]
        for opni in output_niis:
            fsl.ExtractROI(in_file=opni, roi_file=str(opni).replace(".nii.gz", "_1.nii.gz"), t_min=0, t_size=1).run()

        # drawing explicitly with overlay
        draw_images_niis(output_niis_1, out_dir=self.log_dir / 'se_topup_check',
                        overlay=self.session_anat_gre)
        mp4_from_pngs(sorted(list((self.log_dir / 'se_topup_check').glob('*.png'))),
                output_mp4=self.log_dir / 'se_topup_check' / f'se_topup_check_{self.subject}_{self.session}.mp4')
        (self.fmap_temp_dir / 'se_topup_check').mkdir(exist_ok=True)
        merger = pe.Node(fsl.Merge(dimension='t', in_files=output_niis, merged_file=self.fmap_temp_dir / 'se_topup_check' / f'se_topup_all.nii.gz'), name='merger')
        merger.base_dir = str(self.fmap_temp_dir)
        merger.run()

        self.logger.debug(f"Finished SE topup calculations. Checks in {self.fmap_temp_dir / 'se_topup_check'}")

    def run_moco(self):
        self.logger.debug(f"MCFlirt moco started")

        # use fieldmap (for me PA phase encoding) as target for moco
        moco_targets, moving_imgs, masks = [], [], []
        for block, files in self.sdc_block_files.items():
            for i, ff in enumerate(files["func_files"]):
                moco_targets.append(str(self.fmap_temp_dir / (block + '_PA') / 'nu_file' / files[f'fmap_se_PA_file'][0].name).replace('.nii.gz', '_mcf_mean_corrected.nii.gz'))
                moving_imgs.append(str(ff))
                masks.append(str(self.fmap_temp_dir / (block + '_PA') / 'brainmask' / files[f'fmap_se_PA_file'][0].name).replace('.nii.gz', '_mcf_mean_corrected_brain_mask.nii.gz'))

        # move function
        def move_mat_files(mat_files):
            from pathlib import Path
            import shutil
            new_names = []

            for mf in mat_files:
                pmf = Path(mf)
                new_name = pmf.parent / str(pmf.parent.name).replace('.nii.gz', f'_{str(pmf.name)}')
                shutil.copyfile(mf, new_name)
                new_names.append(new_name)
            return new_names

        # nodes
        input_node = pe.Node(
            IdentityInterface(
                fields=[
                    "moco_targets",
                    "moving_imgs",
                    "masks",
                    "output_directory",
                ]
            ),
            name="inputspec",
        )
        output_node = pe.Node(
            IdentityInterface(fields=(["transforms", "corr_imgs", "mean_imgs", "std_imgs", "par_files", "corr_imgs_masked", "mean_n4_imgs"])),
            name="outputspec",
        )
        datasink = pe.Node(nio.DataSink(), name="sinker")
        datasink.inputs.parameterization = False

        # other nodes
        moco_node = pe.MapNode(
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
            iterfield=["in_file", "ref_file"],
        )
        tmean_node = pe.MapNode(interface=fsl.maths.MeanImage(dimension="T"), name="tmean", iterfield=["in_file"])
        tstd_node = pe.MapNode(interface=fsl.maths.StdImage(dimension="T"), name="tstd", iterfield=["in_file"])
        n4_node = pe.MapNode(interface=N4BiasFieldCorrection(), name="n4", iterfield=["input_image"])
        mask_node = pe.MapNode(interface=fsl.maths.ApplyMask(), name="mask", iterfield=["in_file", "mask_file"])
        move_node = pe.MapNode(Function(input_names=["mat_files"], output_names=["new_names"], function=move_mat_files), name="move_mat_files", iterfield=["mat_files"])
        mask_n4_node = pe.MapNode(interface=fsl.maths.ApplyMask(), name="mask_n4", iterfield=["in_file", "mask_file"])

        # workflow
        moco_wf = pe.Workflow(name="moco_wf")
        moco_wf.connect(
            [
                (input_node, moco_node, [("moco_targets", "ref_file"),
                                        ("moving_imgs", "in_file")]),
                (moco_node, output_node, [("out_file", "corr_imgs"),
                                        ("par_file", "par_files")]),
                (moco_node, move_node, [("mat_file", "mat_files")]),
                (move_node, output_node, [("new_names", "transforms")]),
                (moco_node, tmean_node, [("out_file", "in_file")]),
                (moco_node, tstd_node, [("out_file", "in_file")]),
                (moco_node, mask_node, [("out_file", "in_file")]),
                (input_node, mask_node, [("masks", "mask_file")]),
                (mask_node, output_node, [("out_file", "corr_imgs_masked")]),
                (tmean_node, output_node, [("out_file", "mean_imgs")]),
                (tmean_node, n4_node, [("out_file", "input_image")]),
                (tstd_node, output_node, [("out_file", "std_imgs")]),
                (n4_node, output_node, [("output_image", "mean_n4_imgs")]),
                (n4_node, mask_n4_node, [("output_image", "in_file")]),
                (input_node, mask_n4_node, [("masks", "mask_file")]),
                (mask_n4_node, output_node, [("out_file", "mean_n4_masked_imgs")]),
                (input_node, datasink, [("output_directory", "base_directory")]),
                (output_node, datasink, [("corr_imgs", "moco_corr_imgs"),
                                        ("corr_imgs_masked", "moco_corr_imgs_masked"),
                                        ("transforms", "moco_transforms"),
                                        ("par_files", "moco_params"),
                                        ("mean_imgs", "moco_mean_imgs"),
                                        ("std_imgs", "moco_std_imgs"),
                                        ("mean_n4_imgs","moco_mean_n4_imgs"),
                                        ("mean_n4_masked_imgs", "moco_mean_n4_masked_imgs")]),
            ]
        )

        moco_wf.base_dir = self.func_temp_dir
        # input
        input_node.inputs.moco_targets = moco_targets
        input_node.inputs.masks = masks
        input_node.inputs.moving_imgs = moving_imgs
        input_node.inputs.output_directory = str(self.func_temp_dir)

        # run
        moco_wf.run('MultiProc', plugin_args={'n_procs': self.system_info['n_cpus']})
    
    def run_sdc_coreg(self):
        """Run the lean SE->inplane registration.

        This version removes the ANTs-based create_se2gre_fieldmap_workflow and instead:
          1) Applies the topup initial moving transform (from the SDC stage) to the moco mean
                    2) Runs FireANTs rigid -> affine -> SyN to the GRE inplane
          3) Exports the FireANTs SyN warpfield in ANTs format for downstream concatenation
        """

        def _rigid_matrix(reg_obj):
            """Return a 4x4 matrix tensor for rigid registration across fireants versions."""
            if hasattr(reg_obj, "get_rigid_matrix"):
                return reg_obj.get_rigid_matrix().detach()
            if hasattr(reg_obj, "get_affine_matrix"):
                return reg_obj.get_affine_matrix().detach()
            raise AttributeError(
                "RigidRegistration object has neither get_rigid_matrix() nor get_affine_matrix()."
            )

        (self.fmap_temp_dir / 'topup2gre').mkdir(exist_ok=True)
        (self.fmap_temp_dir / 'topup2gre_check').mkdir(exist_ok=True)

        anat_path = self.anat_temp_dir / 'gre' / 'nu' / self.inplane_anat_file.name.replace('.nii.gz', '_corrected.nii.gz')
        brain_path = self.anat_temp_dir / 'gre' / 'masked_file' / self.inplane_anat_file.name.replace('.nii.gz', '_corrected_brain.nii.gz')
        if not anat_path.exists() or not brain_path.exists():
            raise FileNotFoundError(
                "Missing GRE inplane outputs required for SE->GRE coregistration. "
                "If you cleaned temp, re-run stage 'anat'. "
                f"anat: {anat_path} (exists={anat_path.exists()}), "
                f"brain: {brain_path} (exists={brain_path.exists()})"
            )

        target_anat = str(brain_path) # use masked inplane
        target_batch = BatchedImages([Image.load_file(target_anat)])
        output_niis = [Path(target_anat)]

        for block, files in self.sdc_block_files.items():
            for i, ff in enumerate(files["func_files"]):
                
                # Input: moco mean (already used as target in older pipeline)
                moving_file = str(self.func_temp_dir / 'moco_mean_n4_masked_imgs' / ff.name.replace('.nii.gz', '_mcf_mean_corrected_masked.nii.gz'))
                # moving_file = str(self.func_temp_dir / 'moco_mean_n4_imgs' / ff.name.replace('.nii.gz', '_mcf_mean_corrected.nii.gz'))

                # Topup initial moving transform from SDC stage
                ## HARDCODED PE_DIR
                imt = str(
                    self.fmap_temp_dir
                    / f'{block}'
                    / 'topup'
                    / 'initial_moving_transform'
                    / files['fmap_se_PA_file'][0].name.replace('.nii.gz', '_mcf_mean_corrected_merged_field_disp.nii.gz')
                )

                # Output folder layout (keeps compatibility with downstream concatenation)
                out_base = self.fmap_temp_dir / f'topup2gre_{block}_{i}'
                se2inplane_dir = out_base / 'SE_to_inplane_image'
                se2inplane_dir.mkdir(parents=True, exist_ok=True)

                # Step A: apply topup initial moving transform (pre-warp into a better starting space)
                out_file = str(se2inplane_dir / ff.name.replace('itk-unwarped.nii.gz', 'warped.nii.gz'))
                self.logger.info(f"[se2gre] Use moco_mean_n4_imgs moving_file for {block} idx={i}")
                ApplyTransforms(
                    input_image=moving_file,
                    reference_image=target_anat,
                    transforms=[imt],
                    output_image=str(out_file),
                    interpolation='LanczosWindowedSinc',
                    num_threads=80,
                ).run()
                moving_batch = BatchedImages([Image.load_file(str(out_file))])

                # Step B: FireANTs rigid
                rigid_cfg = self.sdc_config["fireants_se2inplane_per_run"].get('Rigid')
                if rigid_cfg is None:
                    rigid_cfg = self.sdc_config["fireants_se2inplane_per_run"]['Affine']
                    self.logger.warning(
                        "[se2gre] Config missing sdc.fireants_se2inplane_per_run.Rigid; reusing Affine settings for Rigid stage"
                    )
                if RigidRegistration is None:
                    raise ImportError(
                        "RigidRegistration is not available in the installed 'fireants' package. "
                        "Install a fireants version that provides RigidRegistration."
                    )
                self.logger.info(f"[se2gre] Running FireANTs rigid for {block} idx={i}")
                try:
                    rigid = RigidRegistration(
                        scales=rigid_cfg['scales'],
                        iterations=rigid_cfg['iterations'],
                        fixed_images=target_batch,
                        moving_images=moving_batch,
                        optimizer=rigid_cfg.get('optim', 'Adam'),
                        optimizer_lr=rigid_cfg.get('lr', 3e-4),
                        cc_kernel_size=rigid_cfg.get('cc_kernel_size', 5),
                        tolerance=rigid_cfg.get('tolerance', 1e-8),
                    )
                except TypeError:
                    rigid = RigidRegistration(
                        scales=rigid_cfg['scales'],
                        iterations=rigid_cfg['iterations'],
                        fixed_images=target_batch,
                        moving_images=moving_batch,
                        optimizer=rigid_cfg.get('optim', 'Adam'),
                        optimizer_lr=rigid_cfg.get('lr', 3e-4),
                        cc_kernel_size=rigid_cfg.get('cc_kernel_size', 5),
                    )
                rigid.optimize() # rigid.optimize(save_transformed=True)

                # Get final moved image explicitly (single volume)
                warp = rigid.get_warp_parameters(
                    fixed_images=target_batch,
                    moving_images=moving_batch,
                )
                
                rigid_moved = fireants_interpolator(
                    moving_batch(),
                    affine=warp['affine'],
                    out_shape=warp['out_shape'],
                    mode='bilinear',
                    align_corners=True,
                )[0]  # first (and only) batch element
                print("rigid_moved shape:", rigid_moved.shape)

                # QC image
                rigid_qc = str(out_file).replace('.nii.gz', '_rigid.nii.gz')
                im_in = nb.load(target_anat)
                rigid_arr = rigid_moved.detach().cpu().numpy()
                rigid_vol = np.transpose(np.squeeze(rigid_arr), (2,1,0))
                nb.Nifti1Image(
                    rigid_vol,
                    affine=im_in.affine,
                    header=im_in.header,
                ).to_filename(rigid_qc)

                # save ants registration file
                rigid_txt = str(out_file).replace('.nii.gz', '_rigid_ants.txt')
                if hasattr(rigid, 'save_as_ants_transforms'):
                    rigid.save_as_ants_transforms(rigid_txt)

                A = _rigid_matrix(rigid).cpu().numpy()  # 4x4
                print(A)
                print("Rigid matrix:", _rigid_matrix(rigid))
            
                # Step C: FireANTs affine (warm-start from rigid when supported)
                aff_cfg = self.sdc_config["fireants_se2inplane_per_run"]['Affine']
                self.logger.info(f"[se2gre] Running FireANTs affine for {block} idx={i}")
                affine_warm_started = False
                try:
                    affine = AffineRegistration(
                        scales=aff_cfg['scales'],
                        iterations=aff_cfg['iterations'],
                        fixed_images=target_batch,
                        moving_images=moving_batch,
                        optimizer=aff_cfg['optim'],
                        tolerance=aff_cfg['tolerance'],
                        optimizer_lr=aff_cfg['lr'],
                        cc_kernel_size=aff_cfg['cc_kernel_size'],
                        init_rigid=_rigid_matrix(rigid), # was init_affine
                    )
                    affine_warm_started = True
                except TypeError:
                    affine = AffineRegistration(
                        scales=aff_cfg['scales'],
                        iterations=aff_cfg['iterations'],
                        fixed_images=target_batch,
                        moving_images=moving_batch,
                        optimizer=aff_cfg['optim'],
                        tolerance=aff_cfg['tolerance'],
                        optimizer_lr=aff_cfg['lr'],
                        cc_kernel_size=aff_cfg['cc_kernel_size'],
                    )
                affine.optimize() # affine.optimize(save_transformed=True)

                # QC image
                warp = affine.get_warp_parameters(
                    fixed_images=target_batch,
                    moving_images=moving_batch,
                )
                moved_affine = fireants_interpolator(
                    moving_batch(),
                    affine=warp['affine'],
                    out_shape=warp['out_shape'],
                    mode='bilinear',
                    align_corners=True,
                )[0]

                warped_out = str(out_file).replace('.nii.gz', '_affine.nii.gz')
                im_in = nb.load(target_anat)
                affine_arr = moved_affine.detach().cpu().numpy()
                affine_vol = np.transpose(np.squeeze(affine_arr), (2,1,0))
                nb.Nifti1Image(
                    affine_vol,
                    affine=im_in.affine,
                    header=im_in.header,
                ).to_filename(warped_out)

                # save ants registration file
                affine_txt = str(out_file).replace('.nii.gz', '_affine_ants.txt')
                if hasattr(affine, 'save_as_ants_transforms'):
                    affine.save_as_ants_transforms(affine_txt)
                
                A = _rigid_matrix(affine).cpu().numpy()  # 4x4
                print(A)
                print("Affine start:", _rigid_matrix(affine))

                # Step D: FireANTs SyN
                syn_cfg = self.sdc_config["fireants_se2inplane_per_run"].get('SyN')
                
                # If no SyN config or SyNRegistration class, fall back to affine-only
                if syn_cfg is None or SyNRegistration is None:
                    self.logger.info(
                        "[se2gre] No SyN config or SyNRegistration unavailable; "
                        "using affine as final SE→GRE warp."
                    )
                   
                    self.logger.info(f"[se2gre] Saved FireANTs affine warpfield: {affine_txt}")                  
                    output_niis.append(Path(warped_out))

                    continue  # skip SyN and go to next run

                self.logger.info(f"[se2gre] Running FireANTs SyN for {block} idx={i}")
                rigid_mat = _rigid_matrix(rigid)
                affine_mat = _rigid_matrix(affine)
                init_affine_for_syn = affine_mat if affine_warm_started else (affine_mat @ rigid_mat) 

                reg = SyNRegistration(
                    scales=syn_cfg['scales'],
                    iterations=syn_cfg['iterations'],
                    fixed_images=target_batch,
                    moving_images=moving_batch,
                    cc_kernel_size=syn_cfg['cc_kernel_size'],
                    smooth_grad_sigma=syn_cfg['smooth_grad_sigma'],
                    smooth_warp_sigma=syn_cfg['smooth_warp_sigma'],
                    tolerance=syn_cfg['tolerance'],
                    optimizer=syn_cfg['optim'],
                    optimizer_lr=syn_cfg['lr'],
                    loss_type=syn_cfg.get('loss_type', 'cc'),
                    init_affine=init_affine_for_syn,
                )
                reg.optimize()
                moved = reg.evaluate(target_batch, moving_batch)

                # Export warpfield for downstream concatenation (expected filename)
                if not hasattr(reg, 'save_as_ants_transforms'):
                    raise NotImplementedError(
                        "SyNRegistration object does not support save_as_ants_transforms(); "
                        "cannot export warp for downstream transform concatenation."
                    )
                reg.save_as_ants_transforms(str(out_file).replace('.nii.gz', '_ants-wf.nii.gz'))
                self.logger.info(f"[se2gre] Saved FireANTs warpfield: {str(out_file).replace('.nii.gz', '_ants-wf.nii.gz')}")

                # QC image
                warped_out = str(out_file).replace('.nii.gz', '_fat.nii.gz')
                im_in = nb.load(target_anat)
                nb.Nifti1Image(
                    moved.detach().cpu().numpy().squeeze().T,
                    affine=im_in.affine,
                    header=im_in.header,
                ).to_filename(warped_out)
                output_niis.append(Path(warped_out))

        # diagnostics
        draw_images_niis(output_niis, out_dir=self.log_dir / 'topup2gre_check')
        mp4_from_pngs(
            sorted(list((self.log_dir / 'topup2gre_check').glob('*.png'))),
            output_mp4=self.log_dir / 'topup2gre_check' / f'{self.subject}_{self.session}_topup2gre_check_{self.subject}_{self.session}.mp4',
        )


    def run_concatenate_and_transform(self, epi_space: Optional[str] = None, resolution: Optional[str] = None):   
        """Concatenate the transforms created in this class's run history and apply them to the functional files.

        This method processes functional MRI data by applying a series of transformations
        to correct for various distortions and align the data to a fiducial anatomical space.
        The transformations include gradient nonlinearity correction, motion correction,
        topup correction, and alignment to a fiducial space.

        Args:
            epi_space (str): The target EPI space resolution. Default is 'epi_1.25mm'.
            this space should have been created in the fiducial anatomy preprocessing.

        Steps:
            1. Split up the functional files into single-timepoint files.
            2. Apply the following transforms:
                - Gradient nonlinearity correction
                - Motion correction
                - Topup correction
                - Topup to GRE alignment (rigid/affine/syn per run, calculated using fireants)
                - GRE to fiducial alignment
            3. Concatenate the transforms to get the final transform for each TR.
            4. Apply the concatenated transforms to the functional files.

        Note:
            The method assumes that the necessary directories and files are correctly set up
            and available in the specified paths.

        """
        if epi_space is not None and resolution is not None:
            raise ValueError("Provide only one of epi_space or resolution (config resolution name).")

        if resolution is not None:
            epi_space = self._epi_space_from_resolution_name(resolution)

        if epi_space is None:
            epi_space = self._default_epi_space()

        epi_space_fn = self.fiducial_anatomy_dir / epi_space / self.config['epi']['target_filename'].format(subject=self.subject)
        epi_space_mask_fn = self.fiducial_anatomy_dir / epi_space / self.config['epi']['target_brainmask'].format(subject=self.subject)

        # Use grad_nlin warp from persistent store (copied from gnl_dir if needed)
        gnl_tf_fn = self._ensure_grad_nlin_tf()
        # Session-level inplane->fiducial transform must be present in persistent store
        inplane2fiducial_tf_fn = str(self._ensure_inplane2fiducial_tf())
        # Ensure the persistent store has all required transforms (so scratch can be deleted)
        self._preflight_transform_store()

        # Preflight checks (common failure mode: temp directory cleaned between stages)
        missing_static = [p for p in [epi_space_fn, epi_space_mask_fn, gnl_tf_fn] if not Path(p).exists()]
        if missing_static:
            raise FileNotFoundError(
                "Missing required reference/warp files for transform stage. "
                f"Missing: {missing_static}."
            )

        for block, files in self.raw_sdc_block_files.items():
            for i, in_file in enumerate(files["func_files"]):
                self.logger.info(f"Transform: {in_file} | block={block} idx={i}")
                # Motion-correction transforms are stored persistently; ANTs txt conversions are written to scratch.
                raw_name = Path(in_file).name
                desc_name = raw_name.replace('_bold', '_desc-moco_bold', 1) if '_bold' in raw_name else raw_name

                # Prefer BIDS-like stored filenames with desc-moco; fall back to legacy stored filenames.
                moco_0000_new = self._stored_moco_dir() / desc_name.replace(
                    '.nii.gz', '_itk-unwarped_mcf_MAT_0000.mat'
                )
                moco_name_for_store = desc_name if moco_0000_new.exists() else raw_name

                moco_tf_base_fn = str(
                    self._stored_moco_dir()
                    / moco_name_for_store.replace('.nii.gz', '_itk-unwarped_mcf_MAT_{TR}.mat')
                )
                moco_ants_dir = self.func_temp_dir / 'moco_transforms_ants'
                moco_ants_dir.mkdir(parents=True, exist_ok=True)
                moco_ants_tf_base_fn = str(
                    moco_ants_dir
                    / moco_name_for_store.replace('.nii.gz', '_itk-unwarped_mcf_MAT_{TR}-ants.txt')
                )

                # Topup initial moving transform (block-level) from persistent store
                # IB - Modified name
                fmap_name = self.sdc_block_files[block]['fmap_se_PA_file'][0].name.replace(
                    '.nii.gz', '_mcf_mean_corrected_merged_field_disp.nii.gz'
                )
                topup_aff_tf_fn = str(self._stored_topup_disp_field(block, fmap_name))

                # Per-run FireANTs warpfield from persistent store
                greedy_run_inplane_tf_fn = str(self._stored_fireants_warp(Path(in_file).name))
                self.logger.info(f"Using inplane2fiducial transform: {inplane2fiducial_tf_fn}")
                output_directory = self.output_dir / 'func'

                # Persistent store should contain per-run transforms.
                missing_per_run = []
                for p in [Path(topup_aff_tf_fn), Path(greedy_run_inplane_tf_fn), Path(inplane2fiducial_tf_fn)]:
                    if not p.exists():
                        missing_per_run.append(p)
                if missing_per_run:
                    raise FileNotFoundError(
                        "Missing per-run transforms required for final transform stage in persistent store. "
                        "Run 'transforms_save' to sync from scratch. "
                        f"Missing: {missing_per_run}"
                    )
               
                # Apply per-TR transforms locally so we can control ordering.
                # IMPORTANT: ANTs applies transforms in reverse order of specification.
                # Therefore the list must be: LAST-applied -> ... -> FIRST-applied.
                input_files = split_nii(in_file, self.func_temp_dir, overwrite=False)
                mask = image_read(str(epi_space_mask_fn))
                out_files = []
                for tr in range(len(input_files)):
                    nt.LinearTransformsMapping.from_filename(
                        str(moco_tf_base_fn).format(TR=f'{str(tr).zfill(4)}'),
                        fmt='fsl',
                        reference=input_files[tr],
                        moving=input_files[tr],
                    ).to_filename(
                        str(moco_ants_tf_base_fn).format(TR=f'{str(tr).zfill(4)}'),
                        fmt='ants',
                    )
                    opf_this_tr = Path(self.func_temp_dir) / input_files[tr].name.replace(
                        '.nii.gz', f'_space-{epi_space}.nii.gz'
                    )
                    ApplyTransforms(
                        dimension=3,
                        reference_image=epi_space_fn,
                        input_image=input_files[tr],
                        transforms=[
                            inplane2fiducial_tf_fn,
                            greedy_run_inplane_tf_fn,
                            topup_aff_tf_fn,
                            str(moco_ants_tf_base_fn).format(TR=f'{str(tr).zfill(4)}'),
                            str(gnl_tf_fn),
                        ],
                        interpolation='LanczosWindowedSinc',
                        input_image_type=0,
                        default_value=0,
                        float=True,
                        num_threads=16,
                        output_image=str(opf_this_tr),
                    ).run()
                    out_files.append(str(opf_this_tr))
                    tr_img = image_read(str(opf_this_tr)).mask_image(mask)
                    tr_img.to_filename(str(opf_this_tr))

                total_opf = concat_imgs(out_files)
                total_opf_32 = nb.Nifti1Image(total_opf.get_fdata().astype(np.float32), total_opf.affine, total_opf.header)
                total_opf_32.to_filename(output_directory / Path(in_file).name.replace('.nii.gz', f'_space-{epi_space}.nii.gz'))
                make_mov(
                    image_files=out_files,
                    loop=1,
                    duration=5,
                    labels=None,
                    opd=(self.log_dir / 'func') / Path(in_file).name.replace('.nii.gz', ''),
                    opf=(self.log_dir / 'func') / Path(in_file).name.replace('.nii.gz', '.mp4'),
                )



def warp_run_to_fiducial_epispace_non_fireants(
    in_file: Path,
    epi_space_file: Path,
    epi_space_mask_file: Path,
    gnl_tf_fn: Path,
    moco_tf_base_fn: Path,
    topup_aff_tf_fn: Path,
    inplane2fiducial_tf_fn: Path,
    temp_dir: Path,
    output_dir: Path,
    viz_dir: Path,
    space_name: str,
):
    """Warp a functional run to fiducial EPI space without any Fireants warp.

    This is a copy of aotprep.sdc_wfs.warp_run_to_fiducial_epispace but with the
    Fireants nonlinear SE->inplane warp removed from the transform chain.
    """
    input_files = split_nii(in_file, temp_dir, overwrite=False)
    mask = image_read(str(epi_space_mask_file))
    out_files = []
    for i in range(len(input_files)):
        nt.LinearTransformsMapping.from_filename(
            str(moco_tf_base_fn).format(TR=f"{str(i).zfill(4)}"),
            fmt="fsl",
            reference=input_files[i],
            moving=input_files[i],
        ).to_filename(
            str(moco_tf_base_fn)
            .format(TR=f"{str(i).zfill(4)}")
            .replace(".mat", "-ants.txt"),
            fmt="ants",
        )
        opf_thisTR = Path(temp_dir) / input_files[i].name.replace(
            ".nii.gz", f"_space-{space_name}.nii.gz"
        )

        # Compose transforms without Fireants: GNL -> MOCO -> TOPUP/SE2GRE -> inplane2fiducial
        transforms = [
            gnl_tf_fn,
            str(moco_tf_base_fn)
            .format(TR=f"{str(i).zfill(4)}")
            .replace(".mat", "-ants.txt"),
            topup_aff_tf_fn,
            inplane2fiducial_tf_fn,
        ]

        ApplyTransforms(
            dimension=3,
            reference_image=epi_space_file,
            input_image=input_files[i],
            transforms=transforms,
            interpolation="LanczosWindowedSinc",
            input_image_type=0,
            default_value=0,
            float=True,
            num_threads=16,
            output_image=str(opf_thisTR),
        ).run()
        out_files.append(str(opf_thisTR))
        nii_out = image_read(str(opf_thisTR))
        nii_out = nii_out.mask_image(mask)
        nii_out.to_filename(str(opf_thisTR))
    total_opf = concat_imgs(out_files)
    total_opf_32 = nb.Nifti1Image(
        total_opf.get_fdata().astype(np.float32),
        total_opf.affine,
        total_opf.header,
    )
    total_opf_32.to_filename(
        output_dir / in_file.name.replace(".nii.gz", f"_space-{space_name}.nii.gz")
    )
    make_mov(
        image_files=out_files,
        loop=1,
        duration=5,
        labels=None,
        opd=viz_dir / in_file.name.replace(".nii.gz", ""),
        opf=viz_dir / in_file.name.replace(".nii.gz", ".mp4"),
    )
    return output_dir / in_file.name.replace(".nii.gz", f"_space-{space_name}.nii.gz")

def main():
    # Parse any arguments
    parser = argparse.ArgumentParser(description="Running the AOT preprocessing pipeline.")
    parser.add_argument("-s", "--subject", type=str, help="Subject, as 'sub-001'", required=False, default='sub-006')
    parser.add_argument("-ss", "--session", type=str, help="Session, as 'ses-7t01'", required=False, default='ses-7t01')
    parser.add_argument("-t", "--task", type=str, help="Task, as 'task-locUnc'", required=False, default='task-locUnc')
    parser.add_argument("-st", "--stage", type=str, help="Stage to run: 'all', 'anat', 'sdc', 'moco', 'se2gre', 'transforms_save', 'transform'", required=False, default='all')
    parser.add_argument("-c", "--config", type=str, help="Path to the config file", required=False, default="/data1/projects/dumoulinlab/Lab_members/Bloem/programs/AOT/fmri_preprocessing/config.yml")
    parser.add_argument("--n-cpus", type=int, default=None, help="Number of CPUs to use (overrides config if set)")
    parser.add_argument(
        "--force",
        "--recompute",
        dest="recompute",
        action="store_true",
        help=(
            "Force recomputation: run stages even if expected outputs already exist. "
            "This does NOT delete outputs; it reruns the stage and may overwrite files with the same names."
        ),
    )
    parser.add_argument(
        "--recompute-stages",
        type=str,
        default=None,
        help=(
            "Comma-separated list of stages to recompute (subset of: inplane,sdc,moco,sdc2inplane,transforms_save,transform). "
            "If omitted and --recompute is set, all stages are recomputed."
        ),
    )
    parser.add_argument(
        "-r",
        "--resolution",
        type=str,
        required=False,
        default=None,
        help=(
            "Name of a resolution entry under cfg['epi'] (e.g. 'high_resolution', 'medium_resolution', "
            "'low_resolution', 'super_low_resolution'). If set, overrides cfg['epi']['preproc_resolution'] "
            "for the final transform stage."
        ),
    )
    args = parser.parse_args()

    recompute_stages = None
    if args.recompute_stages:
        recompute_stages = {s.strip() for s in args.recompute_stages.split(',') if s.strip()}

    aotprep = AOTSessionSpatialPreprocessing(
        config_file=args.config,
        subject=args.subject,
        session=args.session,
        task=args.task,
        n_cpus=args.n_cpus)
    if args.stage == 'all':
        aotprep.run_all_stages()
    elif args.stage == 'anat':
        with aotprep._stage_log_context('anat'):
            #if aotprep._anat_done():
            #    aotprep.logger.info("[stage:anat] Outputs already exist. Skipping.")
            #else:
            aotprep.run_gre_anat_preprocessing()
            #aotprep.run_gre_anat_registration()
    elif args.stage == 'sdc':
        with aotprep._stage_log_context('sdc'):
            if aotprep._sdc_done():
                aotprep.logger.info("[stage:sdc] Outputs already exist. Skipping.")
            else:
                aotprep.run_sdc()
    elif args.stage == 'moco':
        with aotprep._stage_log_context('moco'):
            if aotprep._moco_done():
                aotprep.logger.info("[stage:moco] Outputs already exist. Skipping.")
            else:
                aotprep.run_moco()
    elif args.stage == 'se2gre':
        with aotprep._stage_log_context('se2gre'):
            if aotprep._se2gre_done():
                aotprep.logger.info("[stage:se2gre] Outputs already exist. Skipping.")
            else:
                aotprep._select_gpu_with_most_free_memory()
                aotprep.run_sdc_coreg()
                aotprep.logger.info("[stage:se2gre] Releasing GPU memory...")
                aotprep._release_gpu_memory()
    elif args.stage == 'transforms_save':
        with aotprep._stage_log_context('transforms_save'):
            force = aotprep._should_recompute_stage('transforms_save', args.recompute, recompute_stages)
            if aotprep._transforms_save_done() and not force:
                aotprep.logger.info("[stage:transforms_save] Outputs already exist. Skipping.")
            else:
                if force:
                    aotprep.logger.info("[stage:transforms_save] Recompute forced. Running despite existing outputs.")
                aotprep.run_transforms_save()
    elif args.stage == 'transform':
        epi_space = aotprep._epi_space_from_resolution_name(args.resolution)
        with aotprep._stage_log_context(f'transform_{epi_space}'):
            stage_name = f'transform_{epi_space}'
            force = aotprep._should_recompute_stage(stage_name, args.recompute, recompute_stages) or aotprep._should_recompute_stage('transform', args.recompute, recompute_stages)
            if aotprep._transform_done(epi_space) and not force:
                aotprep.logger.info(f"[stage:transform_{epi_space}] Outputs already exist. Skipping.")
            else:
                if force:
                    aotprep.logger.info(f"[stage:transform_{epi_space}] Recompute forced. Running despite existing outputs.")
                aotprep.run_concatenate_and_transform(epi_space=epi_space)

if __name__ == "__main__":
    main()



