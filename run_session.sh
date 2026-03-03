#!/bin/bash

#SBATCH --job-name=sub-004_ses-7t01
#SBATCH --output=/data1/projects/dumoulinlab/Lab_members/Bloem/programs/AOT/scratch/preprocessing_logs/%x_%j.out
#SBATCH --error=/data1/projects/dumoulinlab/Lab_members/Bloem/programs/AOT/scratch/preprocessing_logs/%x_%j.err
#SBATCH --time=48:00:00
#SBATCH --partition=verylong #cuda #verylong
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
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


python aotprep/temp/preprocessing_pipeline/session.py --subject sub-004 --session ses-7t01 --stage transform --n-cpus 10
