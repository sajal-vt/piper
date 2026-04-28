#!/bin/bash

#SBATCH -A stf218
#SBATCH -J a2a 
#SBATCH -o logs/a2a-hybrid-4n-%j.o
#SBATCH -e logs/a2a-hybrid-4n-%j.e
#SBATCH -t 00:20:00
#SBATCH --gpus-per-node 8
##SBATCH -p batch
#SBATCH -q debug
##SBATCH --ntasks-per-node=8
##SBATCH --exclusive
##SBATCH --cluster-constraint=green
#SBATCH -N 1

export OMP_NUM_THREADS=4
set +x

source /lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/set_env_tutel.sh

export CUDA_DEVICE_MAX_CONNECTIONS=1
export HF_HOME=/lustre/orion/stf218/proj-shared/sajal/
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_DATASETS_OFFLINE=0

ranks_per_node=8
gpus_per_rank=$((8/$ranks_per_node))
ranks_total=$(($ranks_per_node*$SLURM_JOB_NUM_NODES))
echo "total ranks = "-$ranks_total

export all_proxy=socks://proxy.ccs.ornl.gov:3128/
export ftp_proxy=ftp://proxy.ccs.ornl.gov:3128/
export http_proxy=http://proxy.ccs.ornl.gov:3128/
export https_proxy=http://proxy.ccs.ornl.gov:3128/
export no_proxy='localhost,127.0.0.0/8,*.ccs.ornl.gov'

PYTORCH_HIP_ALLOC_CONF="expandable_segments:True,max_split_size_mb:512,garbage_collection_threshold:0.5"

nodes_total=$SLURM_JOB_NUM_NODES

scontrol show hostnames $SLURM_NODELIST > job.node.list
input="./job.node.list"
readarray -t arr <"$input"
first=${arr[0]}
echo "first=" $first
ips=`ssh $first hostname -I`
read -ra arr <<< ${ips}
export MASTER_ADDR=${arr[0]}
echo "MASTER_ADDR=" $MASTER_ADDR

export TOKENIZERS_PARALLELISM=true
unset NCCL_DEBUG
export MPICH_GPU_SUPPORT_ENABLED=1

#export PYTHON_EXE=/lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/moe_env_6.3.1/bin/python
export PYTHON_EXE=python

time srun -u -n2 -c4 --ntasks-per-node=2 --gpus-per-node=2 $PYTHON_EXE test_mpi_torch.py 

'''
echo "On FOUR NODES"
time srun -u -n32 -c4 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE all2all_dist_all_optimized.py 

echo "On EIGHT NODES"
time srun -u -n64 -c4 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE all2all_dist_all_optimized.py 


echo "On SIXTEEN NODES"
time srun -u -n128 -c4 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE all2all_dist_all_optimized.py 


echo "On THIRTY-TWO NODES"
time srun -u -n256 -c4 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE all2all_dist_all_optimized.py 
'''
