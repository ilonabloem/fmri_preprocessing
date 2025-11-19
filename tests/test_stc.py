import unittest
import numpy as np
import nibabel as nb
from tempfile import gettempdir
import shutil, os
from pathlib import Path

from aotprep.processing_pipeline.stc import SliceTimeCorrecter




def construct_signal(TR, nTRs, freq, offset=0):
    """
    Constructs a signal based on the given parameters.

    Parameters
    ----------
    TR : float
        Repetition time.
    nTRs : int
        Number of TRs.
    freq : float
        Frequency of the signal.
    offset : float, optional
        Offset for the signal. Default is 0.

    Returns
    -------
    tuple
        Tuple containing the TR timepoints and the constructed signal.
    """
    TR_timepoints = np.linspace(0, TR*nTRs, nTRs, endpoint=False) + offset
    signal = np.sin(2 * np.pi * TR_timepoints * freq)
    return TR_timepoints, signal

class TestSTC(unittest.TestCase):
    """
    Unit test class for testing sum functionality.
    """
    acq_TR = 1.6
    acq_nTRs = 162  # 81*1.6/0.9 = 144 # target nr TRs is integer
    res_TR = 0.9
    orig_freq = 1 / 10.0
    n_slices = 81
    mb_factor = 3
    slice_size = (10, 10)

    def setUp(self):
        self.acq_data = np.zeros(
            (self.slice_size[0], self.slice_size[1], self.n_slices, self.acq_nTRs))
        self.acq_timepoints = np.zeros((self.n_slices, self.acq_nTRs))
        self.target_data = np.zeros(
            (self.slice_size[0], self.slice_size[1], self.n_slices, int(self.acq_nTRs*self.acq_TR/self.res_TR)))
        self.target_timepoints = np.zeros((self.n_slices, int(self.acq_nTRs*self.acq_TR/self.res_TR)))
        self.slice_times = np.array([(i % (self.n_slices/self.mb_factor)) * \
                self.acq_TR / self.n_slices for i in range(self.n_slices)])
        for i in range(self.n_slices):
            # set up the flip of the slicetimes for the acq data
            self.acq_timepoints[i, :], self.acq_data[:, :, i, :] = construct_signal(
                self.acq_TR, self.acq_nTRs, self.orig_freq, offset=self.slice_times[::-1][i])
            self.target_timepoints[i, :], self.target_data[:, :, i, :] = construct_signal(
                self.res_TR, int(self.acq_nTRs*self.acq_TR/self.res_TR), self.orig_freq, offset=0.0)
        td = Path(gettempdir())
        self.acq_filename = td / 'acq.nii.gz'
        nb.Nifti1Image(self.acq_data, np.eye(4)).to_filename(self.acq_filename)
        self.target_filename = td / 'target.nii.gz'
        nb.Nifti1Image(self.target_data, np.eye(4)).to_filename(self.target_filename)

    def tearDown(self) -> None:
        if self.acq_filename.is_file():
            os.remove(self.acq_filename)
        if self.target_filename.is_file():
            os.remove(self.target_filename)
        return super().tearDown()

    def test_stc(self):
        stc = SliceTimeCorrecter(nii_filename=self.acq_filename, TR=self.acq_TR, slice_times=self.slice_times)
        mean_error = np.nanmean(np.abs((stc.correct_data(new_TR=self.res_TR, interp_type='pchip', extrapolate=True) - self.target_data)))
        print(mean_error)
        self.assertTrue(mean_error < 0.1)


if __name__ == '__main__':
    unittest.main()
