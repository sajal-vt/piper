#!/bin/bash

#SBATCH -A stf218
#SBATCH -J a2a 
#SBATCH -o logs/a2a-fused-affine-512n-%j.o
#SBATCH -e logs/a2a-fused-affine-512n-%j.e
#SBATCH -t 00:30:00
#SBATCH --gpus-per-node 8
##SBATCH -p batch
##SBATCH -q debug
##SBATCH --ntasks-per-node=8
##SBATCH --exclusive
##SBATCH --contiguous
##SBATCH --switches=1
##SBATCH --cluster-constraint=green
#SBATCH -N 512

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

#time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE all2all_scratch.py
#time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE all2all_scratch_affine.py
#time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE all2all_scratch_v3.py
#time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE all2all_scratch_v4.py
echo "Trial 1"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest $PYTHON_EXE all2all_dist_all_optimized_affine.py 4096
echo "Trial 2"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest $PYTHON_EXE all2all_dist_all_optimized_affine.py 8192
echo "Trial 3"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest $PYTHON_EXE all2all_dist_all_optimized_affine.py 16384
echo "Trial 4"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest $PYTHON_EXE all2all_dist_all_optimized_affine.py 32768
echo "Trial 5"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest $PYTHON_EXE all2all_dist_all_optimized_affine.py 65536
echo "Trial 5"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest $PYTHON_EXE all2all_dist_all_optimized_affine.py 131072
echo "Trial 6"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest $PYTHON_EXE all2all_dist_all_optimized_affine.py 262144
echo "Trial 7"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest $PYTHON_EXE all2all_dist_all_optimized_affine.py 524288
echo "Trial 8"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest $PYTHON_EXE all2all_dist_all_optimized_affine.py 1048576
echo "Trial 9"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest $PYTHON_EXE all2all_dist_all_optimized_affine.py 4194304
echo "Trial 10"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest $PYTHON_EXE all2all_dist_all_optimized_affine.py 8388608
echo "Trial 11"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest $PYTHON_EXE all2all_dist_all_optimized_affine.py 16777216
echo "Trial 12"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest $PYTHON_EXE all2all_dist_all_optimized_affine.py 33554432

