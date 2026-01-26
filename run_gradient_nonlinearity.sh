#!/bin/bash

#SBATCH --job-name=sub-004_ses-7t02_gradnonlin
#SBATCH --output=/data1/projects/dumoulinlab/Lab_members/Bloem/programs/AOT/scratch/preprocessing_logs/%x.out
#SBATCH --error=/data1/projects/dumoulinlab/Lab_members/Bloem/programs/AOT/scratch/preprocessing_logs/%x.err
#SBATCH --time=04:00:00
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --mail-user=i.bloem@nin.knaw.nl
#SBATCH --mail-type=END #email me when it crashes or better, ends

module load matlab
module load ANTs
module load freesurfer
module load fsl
module load anaconda
module list

cd /data1/projects/dumoulinlab/Lab_members/Bloem/programs/AOT/fmri_preprocessing
echo `pwd`

# gives error when submitted as job (comes from workbench): error while loading shared libraries: libftgl.so.2: cannot open shared object file: No such file or directory
python -u aotprep/temp/preprocessing_pipeline/gradient_nonlinearity.py --sub sub-004 --ses ses-7t02 
