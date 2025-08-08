#!/usr/bin/bash
# cifarfs sbatch  slurm/baseline/experiment-baseline.sbatch --mode=test --dataset=cifar --specific=cifarfs_sota
# omniglot sbatch  slurm/baseline/experiment-baseline.sbatch --mode=test --dataset=omniglot --specific=omniglot_sota
# miniimagenet sbatch  slurm/baseline/experiment-baseline.sbatch --mode=test --dataset=miniimagenet --specific=miniimagenet_sota

# ARRAY TIME
#SBATCH -J baseline-miniimagenet
#SBATCH --array=0-35%3
#SBATCH --output=logs/sup-baseline/miniimagenet/sota/R-%x.%j.out
#SBATCH --error=logs/sup-baseline/miniimagenet/sota/R-%x.%j.err

# General settings
# Max run-time
#SBATCH --time=08:00:00
# Number nodes (1), parallel setup/torchX is not provided.
#SBATCH -N 1
# GPU specification (A4000, A5000), only use A5000 if more VRAM is needed.
#SBATCH -C A4000
# Make CUDA capable device visible to host
#SBATCH --gres=gpu:1

# Configuration for loading correct modules
## Setting shared variables
CUDA_VERSION="11.7"
CUDDN_VERSION="8.6.0.163"


### END BOOKKEEPING ###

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


while [[ $# -gt 0 ]]; do
  case $1 in
    # If the argument starts with "--", it is a named argument
    --*)
      echo $1
      # Extract the argument name by deleting the "--" prefix and the "=" suffix
      arg_name=$(echo $1 | sed 's/--\(.*\)=.*/\1/')
      # Extract the argument value by deleting everything before the "="
      arg_value=$(echo $1 | sed 's/.*=\(.*\)/\1/')
      # Set the variable with the name of the argument to the value of the argument
      eval "$arg_name=$arg_value"
      ;;
  esac
  shift
done

# Check if the named_arg1 variable is set
if [[ "$dataset" ]]; then
  echo "Running on dataset: $dataset"
else
  echo "Dataset was not passed! Exiting..."
  exit
fi

# Check if the named_arg1 variable is set
if [[ "$mode"} ]]; then
  echo "Running in mode: $mode"
else
  echo "Mode was not set! Exiting..."
  exit
fi

# Check if the named_arg1 variable is set
if [[ "$specific"} ]]; then
  echo "Running on subdataset: $specific"
else
  echo "Specific dataset was not set! Exiting..."
  exit
fi

# Utilizing array of tasks, -1 to make zero indexed.
singularity run -e --pwd $WORK_DIR \
	--nv \
	--bind /cm:/cm \
	--bind $IMAGE_DIRECTORY/$LOGGING_DIR:$WORK_DIR/$LOGGING_DIR \
	--bind $IMAGE_DIRECTORY/$MODEL_DIR:$WORK_DIR/$MODEL_DIR \
 	--bind $IMAGE_DIRECTORY/$DATA_DIR:$WORK_DIR/$DATA_DIR \
	$IMAGE_DIRECTORY/$IMAGE_NAME \
	python -m $mode \
	--config config/baseline/$dataset/values_symmetric_$specific.yaml \
	jinja \
	--index=$SLURM_ARRAY_TASK_ID \
  config/baseline/$dataset/eigreptile.json.jinja \
  config/baseline/$dataset/reptile.json.jinja \
  config/baseline/$dataset/imaml.json.jinja \
  config/baseline/$dataset/fomaml.json.jinja
