#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:h100:1
#SBATCH --partition=gpu
#SBATCH --mail-type=ALL
#SBATCH --time=2-00:00:00
#SBATCH --tmp=10G

# Example of bash call for ACGAN training
# sbatch run.sh ~/projet_gan ~/projet_gan/DATASET training

# To be used at mesocentre
cd ~/tensorflow-2.18.0
source env.sh

echo "Total Number of Arguments:" $#
echo "Argument values:" $@

if [ -z "${SLURM_JOB_ID}" ]
then 
	SLURM_JOB_ID="cpu"
	DEVICE="cpu"
else
	DEVICE="cuda"
fi
echo "Job" $SLURM_JOB_ID

# Add script path to manage different project locations
SCRIPT_PATH=$1
echo "SCRIPT_PATH = " $SCRIPT_PATH
DATA_PATH=$2
echo "DATA_PATH = " $DATA_PATH
OPTION=$3	# "training" or "inference"
echo "OPTION = " $OPTION

# Prepare working directory on node
# Reminder : we requested 10GB as scratch space, the total amount of data in
# $WORKDIR should not exceed that size.
WORKDIR=/storage/scratch/$LOGNAME/$SLURM_JOB_ID
mkdir -p $WORKDIR && cd $WORKDIR || exit -1 
echo "WORKDIR = " $WORKDIR
TMPDIR=$WORKDIR/tmp
mkdir -p $TMPDIR
echo "TMPDIR = " $TMPDIR
export TMPDIR

INPUTDIRSCRATCH=$WORKDIR/input
mkdir -p $INPUTDIRSCRATCH && cd $INPUTDIRSCRATCH || exit -1 
echo "INPUTDIRSCRATCH = " $INPUTDIRSCRATCH

OUTPUTDIRSCRATCH=$WORKDIR/output
mkdir -p $OUTPUTDIRSCRATCH && cd $OUTPUTDIRSCRATCH || exit -1 
echo "OUTPUTDIRSCRATCH = " $OUTPUTDIRSCRATCH

OUTPUTDIR=$SCRIPT_PATH/results/$SLURM_JOB_ID
mkdir -p $OUTPUTDIR && cd $OUTPUTDIR || exit -1 
echo "OUTPUTDIR = " $OUTPUTDIR

cd $SCRIPT_PATH

# Training - ACGAN for medical image generation
echo "Copying dataset to scratch space..."
cp -r $DATA_PATH/* $INPUTDIRSCRATCH/

echo "Starting ACGAN training..."
python acgan_oct.py \
	--data_dir $INPUTDIRSCRATCH \
	--output_dir $OUTPUTDIRSCRATCH \
	--model_dir $OUTPUTDIRSCRATCH/models \
	--epochs 200 \
	--batch_size 32 \
	--img_size 256 \
	--lr_g 1e-4 \
	--lr_d 2e-4 \
	--seed 1

# Copy models and outputs to permanent storage
echo "Copying results to permanent storage..."
cp -r $OUTPUTDIRSCRATCH/* $OUTPUTDIR/

# Clean-up the working directory
rm -rf $WORKDIR
