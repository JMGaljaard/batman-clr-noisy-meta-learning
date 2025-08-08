#!/usr/bin/bash

# ARRAY TIME
#SBATCH -J cfs-ssl-dcl-noisy
#SBATCH --array=0-44%9
#SBATCH --output=logs/contrastive_v2/cifarfs/noisy/R-(bat)manifold-%x.%j.out
#SBATCH --error=logs/contrastive_v2/cifarfs/noisy/R-(bat)manifold-%x.%j.err

# General settings
# Max run-time
#SBATCH --time=00:20:00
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

# Utilizing array of tasks, -1 to make zero indexed. Test with meta-baseline style loss (slow)
singularity run -e --pwd $WORK_DIR \
	--nv \
	--bind /cm:/cm \
	--bind $IMAGE_DIRECTORY/$LOGGING_DIR:$WORK_DIR/$LOGGING_DIR \
	--bind $IMAGE_DIRECTORY/$MODEL_DIR:$WORK_DIR/$MODEL_DIR \
 	--bind $IMAGE_DIRECTORY/$DATA_DIR:$WORK_DIR/$DATA_DIR \
	$IMAGE_DIRECTORY/$IMAGE_NAME \
	python -m test_contrastive \
	--adaptation=meta_baseline \
	--config config/contrastive/cifar/values_symmetric_cifarfs.yaml \
	jinja \
	--index=$SLURM_ARRAY_TASK_ID \
	config/contrastive/cifar/fomaml.manifold.json.jinja \
  config/contrastive/cifar/fomaml.batmanifold.json.jinja \
  config/contrastive/cifar/eigreptile.manifold.json.jinja \
  config/contrastive/cifar/imaml.manifold.json.jinja \
  config/contrastive/cifar/imaml.batmanifold.json.jinja \
  config/contrastive/cifar/reptile.batmanifold.json.jinja \
  config/contrastive/cifar/eigreptile.batmanifold.json.jinja \
  config/contrastive/cifar/reptile.manifold.json.jinja \
  config/contrastive/cifar/reptile.json.jinja \
  config/contrastive/cifar/eigreptile.json.jinja \
  config/contrastive/cifar/imaml.json.jinja \
  config/contrastive/cifar/fomaml.json.jinja

# Utilizing array of tasks, -1 to make zero indexed. Test with fo-maml +ZO style loss (fast)

singularity run -e --pwd $WORK_DIR \
	--nv \
	--bind /cm:/cm \
	--bind $IMAGE_DIRECTORY/$LOGGING_DIR:$WORK_DIR/$LOGGING_DIR \
	--bind $IMAGE_DIRECTORY/$MODEL_DIR:$WORK_DIR/$MODEL_DIR \
 	--bind $IMAGE_DIRECTORY/$DATA_DIR:$WORK_DIR/$DATA_DIR \
	$IMAGE_DIRECTORY/$IMAGE_NAME \
	python -m test_contrastive \
	--adaptation=maml_like \
	--config config/contrastive/cifar/values_symmetric_cifarfs_batman.yaml \
	jinja \
	--index=$SLURM_ARRAY_TASK_ID \
	config/contrastive/cifar/fomaml.manifold.json.jinja \
  config/contrastive/cifar/fomaml.batmanifold.json.jinja \
  config/contrastive/cifar/eigreptile.manifold.json.jinja \
  config/contrastive/cifar/imaml.manifold.json.jinja \
  config/contrastive/cifar/imaml.batmanifold.json.jinja \
  config/contrastive/cifar/reptile.batmanifold.json.jinja \
  config/contrastive/cifar/eigreptile.batmanifold.json.jinja \
  config/contrastive/cifar/reptile.manifold.json.jinja \
  config/contrastive/cifar/reptile.json.jinja \
  config/contrastive/cifar/eigreptile.json.jinja \
  config/contrastive/cifar/imaml.json.jinja \
  config/contrastive/cifar/fomaml.json.jinja
