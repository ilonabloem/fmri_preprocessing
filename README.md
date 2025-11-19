# preprocessing
plans, code, etc for preprocessing of AOT data


## Functional:

Outline of the steps to take: 

- PAR-REC conversion
- BIDS 
- NORDIC
- Slice-Time Correction upscale the TR to 0.9s (cf. NSD)
- Either:
  1. fmriprep without slice-time correction -> T1w space is most important here
  2. our own inplane_anat stuff (TBD) -> high-res upsampled EPI space is most important here
- GLMSingle

## Anatomy:
- anatomical segmentation (Jurjen's pipeline)
- manual segmentation (after Freesurfer 7.3 in fmriprep 2023.... or smt else)    
