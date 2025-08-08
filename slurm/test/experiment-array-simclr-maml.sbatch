#!/usr/bin/bash

# ARRAY TIME
#SBATCH -J maml-contrastive-v2-head
#SBATCH --array=0-26%3
#SBATCH --output=logs/test/maml/R-%x.%j.out
#SBATCH --error=logs/test/maml/R-%x.%j.err

# General settings
# Max run-time
#SBATCH --time=02:30:00
# Number nodes (1)
#SBATCH -N 1
# GPU specification (A4000, A5000)
#SBATCH -C A4000
# Make CUDA capable device visible to host
#SBATCH --gres=gpu:1



# Configuration for loading correct modules
## Setting shared variables
CUDA_VERSION="11.7"
CUDDN_VERSION="8.6.0.163"

IMAGE_DIRECTORY="/var/scratch/${USER}"
IMAGE_NAME="diff-maml.sif"

WORK_DIR="/differentiable-maml"
LOGGING_DIR="logging"
MODEL_DIR="models"
DATA_DIR="data"


## Load modules using Lmod
module load cuda${CUDA_VERSION}/toolkit
module load cuDNN/cuda${CUDA_VERSION}
module load singularity

# HACK based on https://modinst.lu.lv/wp-content/uploads/2021/03/Singularity_seminars_Aleksandrs_Gutcaits.pdf
# Set environmental variable for experiment

## Add nvidia driver and CUDA library to path, using SINGULAIRTYENV_ prepended to VAR name, to ensure that
## it will be set by singularity upon startup.
export DRIVER_PATH=/cm/local/apps/cuda-driver/libs/current/lib64
export CUDA_LIB_PATH=/cm/shared/package/cuDNN/${CUDA_VERSION}/${CUDNN_VERSION}/cudnn/cuda/lib64
export SINGULARITYENV_LD_LIBRARY_PATH=$DRIVER_PATH:$CUDA_LIB_PATH

# Alternatively you can add the drivers manually to the container + cuda, but with disk limit this is challenging
# Challenging

# You don't have to mount the home directory, singularity does this automatically
# To mount scratch directory, you can use the following, the directory /var/scratch/$USER will be accessible
#  --bind /var/scratch/:/var/scratch/
# To mount local directory, this is only on the worker that you are running on.
# --bind /local:/local


# Use --nv flag to utilize nvida GPU(s)
# Use --bind /cm:/cm to mount the nvidia drivers to the container (else no GPU support as necessary files.
# are not mounted)
## Uncomment/chagne below, according to your needs.


# echo "Testing nvidia-smi in singularity (i.e. loaded libraries and driver)"
# singularity run --nv --bind /cm:/cm $IMAGE_DIRECTORY/$IMAGE_NAME nvidia-smi
# echo "Running test script with pytorch CUDA information"

# Utilizing array of tasks, -1 to make zero indexed.
singularity run -e --pwd $WORK_DIR \
	--nv \
	--bind /cm:/cm \
	--bind $IMAGE_DIRECTORY/$LOGGING_DIR:$WORK_DIR/$LOGGING_DIR \
	--bind $IMAGE_DIRECTORY/$MODEL_DIR:$WORK_DIR/$MODEL_DIR \
 	--bind $IMAGE_DIRECTORY/$DATA_DIR:$WORK_DIR/$DATA_DIR \
	$IMAGE_DIRECTORY/$IMAGE_NAME \
	python -m test --config config/contrastive/test/cifarfs_v2/dim_128/maml.contrastive.json.jinja jinja --index=$SLURM_ARRAY_TASK_ID --switched config/contrastive/test/cifarfs_v2/dim_128/values_dcl.yaml config/contrastive/test/cifarfs_v2/dim_128/values_odcl_extended.yaml config/contrastive/test/cifarfs_v2/dim_128/values_simclr.yaml


