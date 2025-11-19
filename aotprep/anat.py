import nibabel as nb
import numpy as np
from pathlib import Path
from nilearn import image
from typing import List, Tuple, Optional, Callable
import shutil
from ants import (
    atropos,
    get_ants_data,
    image_read,
    image_write,
    resample_image,
    get_mask,
    registration,
    n4_bias_field_correction,
    write_transform,
)
from .utils import make_gif


def fit_t2star(
    echo_files: list[Path], echo_times: list, min_t2star=0, max_t2star=300
) -> tuple[nb.Nifti1Image]:
    """fit_t2star _summary_

    Parameters
    ----------
    echo_files : list[Path]
        path to magnitude images at multiple echo times
    echo_times : list
        echo times for each of the echo_files
    min_t2star : int, optional
        minimum t2star value, by default 0
    max_t2star : int, optional
        maximum t2star value, by default 300

    Returns
    -------
    tuple[nb.Nifti1Image]
        tuple of nifti images containing T2star and s0 maps, in that order
    """
    n_echoes = len(echo_times)
    example_nii = nb.load(echo_files[0])
    echo_data = np.transpose(
        [nb.load(f).get_fdata() for f in echo_files], axes=(1, 2, 3, 0)
    )

    tmp = np.log(echo_data)
    idx = (tmp > 0).all(-1)

    s0 = np.zeros(echo_data.shape[:3])
    t2star = np.zeros(echo_data.shape[:3])

    x = np.concatenate(
        (np.ones((n_echoes, 1)), -np.array(echo_times)[..., np.newaxis]), 1
    )
    beta, _, _, _ = np.linalg.lstsq(x, tmp[idx].T)

    s0[idx] = np.exp(beta[0])
    t2star[idx] = 1.0 / beta[1]

    # Make millisecond
    t2star *= 1000

    s0 = s0 / np.percentile(s0, 95) * 4095

    t2star[t2star < min_t2star] = min_t2star
    t2star[t2star > max_t2star] = max_t2star

    s0_nii = image.new_img_like(example_nii, s0)
    t2starmap_nii = image.new_img_like(example_nii, t2star)

    return t2starmap_nii, s0_nii

def mask_crop_resample(
    orig_file: Path,
    mask_file: Path,
    resolution: Tuple[int, int, int],
    out_dir: Optional[Path] = None,
    mask_name: Optional[str] = None,
    orig_name: Optional[str] = None,
    plot: bool = True
):
    """
    Masks, crops, and resamples the original file using the provided mask file, and saves the results.

    This function performs the following steps:
    1. Masks the original file with the mask file.
    2. Crops the masked file.
    3. Resamples the cropped file to the specified resolution.
    4. Saves the resulting files in the specified output directory.
    5. Optionally plots the intermediate and final results.

    Parameters
    ----------
    orig_file : pathlib.Path
        File to be masked.
    mask_file : pathlib.Path
        File containing the mask as 1s and 0s.
    resolution : tuple
        Desired resolution for resampling the cropped file.
    out_dir : pathlib.Path, optional
        Directory in which to save the files. If not provided, the original file's parent directory is used.
    mask_name : str, optional
        Suffix to add to the masked file. If not provided, the mask file's name (without extension) is used.
    orig_name : str, optional
        Suffix to add to the original file's backup. If not provided, the original file's name (without extension) is used.
    plot : bool, optional
        Whether to plot the intermediate and final results. Default is True.

    Returns
    -------
    resampled_file : nibabel.Nifti1Image
        The final resampled file.
    """

    orig_name = orig_name if orig_name is not None else orig_file.name.replace(".nii.gz","")
    mask_name = mask_name if mask_name is not None else mask_file.name.replace(".nii.gz","")
    out_dir = out_dir if out_dir is not None else orig_file.parent


    in_file = image_read(str(orig_file))
    mask = image_read(str(mask_file))

    masked_file = in_file.mask_image(mask)
    masked_file.to_filename(out_dir / f'{orig_name}_{mask_name}.nii.gz')
    if plot:
        masked_file.plot(filename=out_dir / f'{orig_name}_{mask_name}.png')

    # crop the masked in_file
    cropped_file = masked_file.crop_image(mask)
    cropped_file.to_filename(out_dir / f'{orig_name}_{mask_name}_crop.nii.gz')
    if plot:
        cropped_file.plot(filename=out_dir / f'{orig_name}_{mask_name}_crop.png')

    # resample the cropped in_file
    resampled_file = cropped_file.resample_image(resolution)
    resampled_file.to_filename(out_dir / f'{orig_name}_{mask_name}_crop_resampled.nii.gz')
    if plot:
        resampled_file.plot(filename=out_dir / f'{orig_name}_{mask_name}_crop_resampled.png')

    return resampled_file


def mask_and_move_sinus(orig_file, mask_file, mask_name, orig_name, out_dir):
    """mask_and_move_sinus masks the orig_file with the mask_file and saves the result in out_dir

    Parameters
    ----------
    orig_file : pathlib.Path
        file to be masked
    mask_file : pathlib.Path
        file containing the mask as 1s and 0s
    mask_name : str
        suffix to add to the masked file
    orig_name : str
        suffix to add to the original file's backup
    out_dir : pathlib.Path
        directory in which to save the files
    """
    orig = nb.load(orig_file)
    mask = nb.load(mask_file)
    tmb_data = orig.get_fdata().copy()
    tmb_data[mask.get_fdata().astype(bool)] = 0
    new_nii = nb.Nifti1Image(tmb_data, orig.affine, orig.header)
    new_nii.to_filename(out_dir / f'{orig_file.name.replace(".nii.gz","")}_{mask_name}.nii.gz')
    shutil.move(orig_file, out_dir / f'{orig_file.name.replace(".nii.gz","")}_{orig_name}.nii.gz')
    shutil.move(out_dir / f'{orig_file.name.replace(".nii.gz","")}_{mask_name}.nii.gz',
                orig_file)

def value_mask_nii(nii: Path,
                   out_file: Path,
                   operator: Callable = np.equal,
                   values: list = [1]) -> None:
    """value_mask_nii masks a nifti file based on a list of values and an operator

    Parameters
    ----------
    nii : Path
        input file
    out_file : Path
        output file
    operator : Callable, optional
        operator function to be called with first argument the data in nii,
        second argument the values, one by one, in values, by default np.equal
    values : list, optional
        list of values to be used as second argument in operator, by default [1]
    """
    im = nb.load(str(nii))
    data = im.get_fdata()

    mask = np.zeros_like(data)
    for v in values:
        mask[operator(data, v)] = 1

    im = nb.Nifti1Image(mask, im.affine, im.header)
    im.to_filename(str(out_file))


def warp_anat(
    moving,
    fixed,
    output_dir,
    output_name,
    initial_transform = None,
    **kwargs,
):
    """warp_anat _summary_

    Parameters
    ----------
    moving : Path
        path to the moving image
    fixed : Path
        path to the fixed image
    output_dir : Path
        output directory
    output_name : str
        output name
    **kwargs
        additional arguments to be passed to ants.registration

    Returns
    -------
    reg_syns : dict
        dictionary containing the registration results, including the warped image
        keys are: ["warpedmovout", "warpedfixout", "fwdtransforms", "invtransforms"]
    """
    from ants import image_read, image_write, registration, write_transform
    from .utils import make_gif

    moving_img = image_read(moving)
    fixed_img = image_read(fixed)

    reg_rigid = registration(
        fixed=fixed_img,
        moving=moving_img,
        initial_transform=initial_transform,
        output_prefix=f"{output_name}_rigid",
        output_dir=output_dir / "reg",
        type_of_transform="Rigid",
        metric="MI",
        radius_or_number_of_bins=32,
        sampling_strategy="Regular",
        sampling_percentage=0.25,
        convergence_threshold=1e-6,
        convergence_window_size=10,
        smoothing_sigmas="4x2x1x0",
        sigma_units=["vox"] * 2,
        shrink_factors="8x4x2x1",
        winsorize_lower_quantile=0.01,
        winsorize_upper_quantile=0.99,
        use_estimate_learning_rate_once=True,
        use_histogram_matching=False,
        number_of_iterations="1000x500x250x100",
        interpolation="BSpline",
        verbose=True,
    )
    reg_rigid["warpedmovout"].plot().savefig(output_dir / f"{output_name}_rigid.png")

    reg_affine = registration(
        fixed=fixed_img,
        moving=moving_img,
        initial_transform=reg_rigid["fwdtransforms"],
        output_prefix=f"{output_name}_affine",
        output_dir=output_dir / "reg",
        type_of_transform="Affine",
        metric="MI",
        radius_or_number_of_bins=32,
        sampling_strategy="Regular",
        sampling_percentage=0.25,
        convergence_threshold=1e-6,
        convergence_window_size=10,
        smoothing_sigmas="4x2x1x0",
        sigma_units=["vox"] * 2,
        shrink_factors="8x4x2x1",
        winsorize_lower_quantile=0.01,
        winsorize_upper_quantile=0.99,
        use_estimate_learning_rate_once=True,
        use_histogram_matching=False,
        number_of_iterations="1000x500x250x100",
        interpolation="BSpline",
        verbose=True,
    )
    reg_affine["warpedmovout"].plot().savefig(output_dir / f"{output_name}_affine.png")

    reg_syns = registration(
        fixed=fixed_img,
        moving=moving_img,
        initial_transform=reg_affine["fwdtransforms"],
        output_prefix=f"{output_name}_syns",
        output_dir=output_dir / "reg",
        type_of_transform="SyN",
        metric="CC",
        radius_or_number_of_bins=32,
        sampling_strategy="Regular",
        sampling_percentage=0.25,
        convergence_threshold=1e-6,
        convergence_window_size=10,
        smoothing_sigmas="4x2x1x0",
        sigma_units=["vox"] * 2,
        shrink_factors="8x4x2x1",
        winsorize_lower_quantile=0.01,
        winsorize_upper_quantile=0.99,
        use_estimate_learning_rate_once=True,
        use_histogram_matching=False,
        number_of_iterations="1000x500x250x100",
        interpolation="BSpline",
        verbose=True,
    )
    reg_syns["warpedmovout"].plot().savefig(output_dir / f"{output_name}_syns.png")

    for k, v in reg_syns.items():
        if k in ["fwdtransforms", "invtransforms"]:
            write_transform(v, output_dir / f"{output_name}_{k}.h5")
        if k in ["warpedmovout", "warpedfixout"]:
            image_write(v, output_dir / f"{output_name}_{k}.nii.gz")

    make_gif(
        [
            output_dir / f"{output_name}_rigid.png",
            output_dir / f"{output_name}_affine.png",
            output_dir / f"{output_name}_syns.png",
        ],
        output_dir / f"{output_name}_reg.gif",
    )

    return reg_syns


# def warp_anat_npe()