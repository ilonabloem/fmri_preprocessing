import json
import numpy as np
import scipy as sp
import nibabel as nb

from pathlib import Path


class SingleSliceTimeCorrecter(object):
    """ SingleSliceTimeCorrecter corrects the data of a single slice from
    their original acquisition time to a new set of timepoints. This is
    accomplished using scipy.interpolate. The class is initialized with
    the original slice data and the original slice acquisition times.
    It can then be used to correct the slice to a new set of times using two
    methods, correct_with_s and correct_univ_int. The former uses spline
    interpolation, while the latter uses other interpolation methods.

    Attributes
    ----------
    input_slice : np.ndarray
        data to be corrected
    slice_times : np.ndarray
        original slice acquisition times
    """

    def __init__(self,
                 input_slice: np.ndarray,
                 slice_times: np.ndarray):
        """__init__ class constructor

        Parameters
        ----------
        input_slice : np.ndarray
            data to be corrected
        slice_times : np.ndarray
            original slice acquisition times
        """
        # self = super().__init__()
        self.input_slice = input_slice
        self.slice_times = slice_times

    def correct(self,
                       new_slice_times: np.ndarray,
                       interp_type: str = 'pchip',
                       *args, **kwargs):
        """correct corrects the input slice using scipy.interpolate

        Parameters
        ----------
        new_slice_times : np.ndarray
            the times at which to evaluate the new slice
        interp_type : str, optional
            method to perform ['pchip', 'cubic', 'cubic_hermite', 'ppoly', 'akima], by default 'pchip'

        Returns
        -------
        np.ndarray
            the new slice evaluated at new_slice_times

        Raises
        ------
        ValueError
            if interp_type is not one of 'pchip', 'cubic', 'cubic_hermite', 'ppoly', 'akima
        """
        if interp_type == 'pchip':
            self.s = sp.interpolate.PchipInterpolator(
                self.slice_times, self.input_slice, axis=-1, *args, **kwargs)
        elif interp_type == 'cubic':
            self.s = sp.interpolate.CubicSpline(
                self.slice_times, self.input_slice, axis=-1, *args, **kwargs)
        elif interp_type == 'cubic_hermite':
            self.s = sp.interpolate.CubicHermiteSpline(
                self.slice_times, self.input_slice, axis=-1, *args, **kwargs)
        elif interp_type == 'ppoly':
            self.s = sp.interpolate.PPoly(
                self.slice_times, self.input_slice, axis=-1, *args, **kwargs)
        elif interp_type == 'akima':
            self.s = sp.interpolate.Akima1DInterpolator(
                self.slice_times, self.input_slice, axis=-1, *args, **kwargs)
        elif interp_type == 'barycentric':
            self.s = sp.interpolate.BarycentricInterpolator(
                self.slice_times, self.input_slice, axis=-1, *args, **kwargs)
        elif interp_type == 'krogh':
            self.s = sp.interpolate.KroghInterpolator(
                self.slice_times, self.input_slice, axis=-1, *args, **kwargs)
        else:
            raise ValueError(
                "interp_type must be one of 'pchip', 'cubic', 'cubic_hermite', 'barycentric', 'ppoly', 'akima'")
        # evaluate at new timepoints
        return self.s(new_slice_times)


class SliceTimeCorrecter(object):
    def __init__(self,
                 nii_filename: Path,
                 json_filename: Path = None,
                 TR: float = None,
                 slice_times: np.ndarray = None) -> None:
        """__init__ _summary_

        Parameters
        ----------
        nii_filename : Path
            input file name
        json_filename : Path, optional
            BIDS json that goes with the input file, by default None
        slice_times : np.ndarray, optional
            numpy array of slice timings, if no BIDS json is provided, by default None

        Raises
        ------
        ValueError
            if neither json_filename nor slice_times is provided
        """
        self.nii_filename = nii_filename
        self.json_filename = json_filename
        if json_filename is not None:
            with open(json_filename) as json_file:
                self.json_data = json.load(json_file)
                self.slice_times = self.json_data['SliceTiming']
        elif slice_times is not None:
            self.slice_times = slice_times
        else:
            raise ValueError(
                "Either json_filename or slice_times must be provided")
        self.nii = nb.load(self.nii_filename)
        self.orig_data = self.nii.get_fdata()
        if TR is None:
            self.TR = self.nii.header['pixdim'][4]
        else:
            self.TR = TR
        assert self.TR > 0, "TR must be greater than 0"
        self.TR_times = np.arange(
            0, self.orig_data.shape[-1]*self.TR, self.TR)
        self.n_slices = self.orig_data.shape[2]
        assert self.n_slices == len(
            self.slice_times), "n_slices must must match slicetiming from json or argument"

    def correct_file(new_TR: float = None,
                     fixed_offset: float = 0.0,
                     interp_type: str = 'pchip',
                     dtype: np.dtype = np.float32,
                     output_filename: Path = None,
                     *args, **kwargs) -> None:
        """
        Corrects the file by applying slice timing correction, wrapping the correct_data function.

        Parameters
        ----------
        new_TR : float, optional
            The new repetition time (TR) to use for the corrected data. If None, the original TR is used.
        interp_type : str, optional
            The type of interpolation to use for the correction. Default is 'interp'.
        output_filename : Path, optional
            The path where the corrected file should be saved. If None, the corrected file is saved in the same location as the original with '_stc' appended to the filename.
        """
        if output_filename is None:
            output_filename = self.nii_filename.parent / \
                (self.nii_filename.stem + '_stc.nii.gz')
        new_data = self.correct_data(
            new_TR=new_TR, interp_type=interp_type, fixed_offset=fixed_offset, dtype=dtype, *args, **kwargs)
        new_nii = nb.Nifti1Image(self.orig_data, self.nii.affine, self.nii.header)
        new_nii.header['pixdim'][4] = new_TR
        new_nii.to_filename(output_filename)

    def correct_data(self,
                     new_TR: float = None,
                     fixed_offset: float = 0.0,
                     interp_type: str = 'pchip',
                     dtype: np.dtype = np.float32,
                     *args, **kwargs) -> np.ndarray:
        """
        Corrects the data by applying slice timing correction.

        Parameters
        ----------
        new_TR : float, optional
            The new repetition time (TR) to use for the corrected data. If None, the original TR is used.
        interp_type : str, optional
            The type of interpolation to use for the correction. Default is 'interp'.

        Returns
        -------
        np.ndarray
            The corrected data as a numpy array.
        """
        if new_TR is None:
            new_TR = self.TR
        new_TR_times = np.arange(
            0, self.orig_data.shape[3]*self.TR, new_TR)
        new_data = np.zeros(self.orig_data.shape[:3] + new_TR_times.shape)

        for i in range(self.n_slices):
            acq_slice_times = self.TR_times + self.slice_times[::-1][i]
            sstc = SingleSliceTimeCorrecter(
                input_slice=self.orig_data[:, :, i, :], slice_times=acq_slice_times)
            new_data[:, :, i, :] = sstc.correct(
                new_TR_times + fixed_offset, interp_type=interp_type, *args, **kwargs)

        return new_data.astype(dtype)
