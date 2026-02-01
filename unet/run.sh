#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:h100:1
#SBATCH --partition=gpu
#SBATCH --mail-type=ALL
#SBATCH --time=2-00:00:00
#SBATCH --tmp=10G

# Example of bash call
# sbatch run.sh ~/mon_projet_segmentation ~/mon_projet_segmentation/Dataset training
# sbatch run.sh ~/mon_projet_segmentation ~/mon_projet_segmentation/Dataset inference test weights.pth

# To be used with conda 
#cd ~/mon_projet_segmentation
#source env.sh

# To be used at mesocentre
cd ~/pytorch-2.6.0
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

# Training
if [ "$OPTION" == "training" ]
then
	# Copy data to scratch
    # Assuming DATA_PATH contains train/val/test folders as seen in project structure
	cp -r $DATA_PATH/train $INPUTDIRSCRATCH
	cp -r $DATA_PATH/val $INPUTDIRSCRATCH
    # If test is needed during training for some reason, uncomment:
    # cp -r $DATA_PATH/test $INPUTDIRSCRATCH

	python train.py \
        --data_dir $INPUTDIRSCRATCH \
        --save_path $OUTPUTDIRSCRATCH/model_best.pth \
        --epochs 30 \
        --batch_size 2

	cp -r $OUTPUTDIRSCRATCH/*.pth $OUTPUTDIR
    # Copy history if it exists (train.py saves it as training_history_masked.pth)
    if [ -f "training_history_masked.pth" ]; then
        mv training_history_masked.pth $OUTPUTDIRSCRATCH
    fi

# Inference
elif [ "$OPTION" == "inference" ]
then
    
    
	SUBSET=$4
    echo "SUBSET = " $SUBSET
	WEIGHT_PATH=$5
	echo "WEIGHT_PATH = " $WEIGHT_PATH

    # Copy necessary data (test set)
	cp -r $DATA_PATH/$SUBSET $INPUTDIRSCRATCH
    
	python test.py \
        --data_dir $INPUTDIRSCRATCH \
        --split $SUBSET \
        --checkpoint $WEIGHT_PATH \
        --out_dir $OUTPUTDIRSCRATCH

	# Copy inference results to output directory
	cp -r $OUTPUTDIRSCRATCH/* $OUTPUTDIR
	
fi

# Copy selected output files into a durable storage, for instance the user HOME directory.
cp -r $OUTPUTDIRSCRATCH/* $OUTPUTDIR

# Clean-up the working directory
rm -rf $WORKDIR
