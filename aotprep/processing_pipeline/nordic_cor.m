% ----------------------------------------------------------------------
% nordic_cor
% ----------------------------------------------------------------------
% Goal of the script :
% Run nordic correction as in this paper
% https://www.nature.com/articles/s41467-021-25431-8
% ----------------------------------------------------------------------
% Function created by Martin SZINTE (martin.szinte@gmail.com)
% ----------------------------------------------------------------------

%clear all

% define nifti folders localy and on server
%server_nifti_dir = 'mszinte@login.mesocentre.univ-amu.fr:/scratch/mszinte/data/gaze_exp/sourcedata/nifti/';
%local_nifti_dir = '/tank/shared/2022/arrow_of_time/sourcedata/pilot/sub-001/mri/nifti';
%local_nifti_dir = "" %'/tank/shared/2022/arrow_of_time/aotfull_niftis/sub-002/ses-01';
%output_dir = ""  %'/tank/shared/2022/arrow_of_time/aotfull_niftis/sub-002/ses-01-nordic';

%get input and output dir from command parameter


% load data from server to local
%system(sprintf('rsync -avuz %s %s',server_nifti_dir,local_nifti_dir))

% get nordic function
dir_fun = which('nordic_cor');
addpath(dir_fun(1:end-12))

% Set nordic settings
ARG.temporal_phase=1;
ARG.phase_filter_width=10;

% get list of files
%subject_num = 1;
%session_num = 1;

%subject = sprintf('sub-00%i',subject_num);
%session = sprintf('ses-0%i',session_num);

phase_files = dir(sprintf('%s/*_phase*',local_nifti_dir));
magnitude_files = dir(sprintf('%s/*_magnitude*',local_nifti_dir));
%remove files that has B0 in the name
%phase_files = phase_files(~contains({phase_files.name},'B0'));
%magnitude_files = magnitude_files(~contains({magnitude_files.name},'B0'));

%manually define files by providing a list

%print all phase files
 
        
phase_files_num = size(phase_files);
%print this number
if phase_files_num > 0
    for phase_file_num = 1:phase_files_num
           
        %cd(sprintf('%s/%s_%s/',local_nifti_dir, subject, session))
        fn_magn_in_name = magnitude_files(phase_file_num).name;
        fn_magn_in = magnitude_files(phase_file_num).folder+"/"+magnitude_files(phase_file_num).name;
        disp(fn_magn_in)
        fn_phase_in = phase_files(phase_file_num).folder+"/"+phase_files(phase_file_num).name;
        disp(fn_phase_in)
        fn_out = sprintf('%s/%s_nordic',output_dir,fn_magn_in_name(1:end-7));
        disp(fn_out)
                
        % run nordic correction

        if ~exist(sprintf('%s.nii.gz',fn_out),'file')

            fprintf(1,'\nCreate nordic correction %s\n\n',fn_out)
            NIFTI_NORDIC(fn_magn_in,fn_phase_in,fn_out,ARG);
            % gzip file
            gzip(sprintf('%s.nii',fn_out))
            delete(sprintf('%s.nii',fn_out))
        else
            fprintf(1,'\nNordic correction %s already exist\n\n',fn_out)
        end                
    end
end
        

exit(0);
% upload data from local to server
%system(sprintf('rsync -avuz %s %s',local_nifti_dir,server_nifti_dir))
