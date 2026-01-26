#!/bin/bash -l

#SBATCH --job-name=aotprepEnv
#SBATCH -a 1 # modify based on number of jobs
#SBATCH --nodes=1
#SBATCH --cpus-per-task=15
#SBATCH --output=/data1/projects/dumoulinlab/Lab_members/Bloem/programs/AOT/out_%x.txt
#SBATCH --error=/data1/projects/dumoulinlab/Lab_members/Bloem/programs/AOT/err_%x_error.txt
#SBATCH --mail-user=i.bloem@nin.knaw.nl
#SBATCH --mail-type=END #email me when it crashes or better, ends

module load anaconda

cd /data1/projects/dumoulinlab/Lab_members/Bloem/programs/AOT/fmri_preprocessing

conda env create -f environment.yml --prefix /home/bloem/.conda/envs/aotprep python=3.10 
