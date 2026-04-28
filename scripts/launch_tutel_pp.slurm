#!/bin/bash

#SBATCH -A stf218
#SBATCH -J moe-nas-16N 
#SBATCH -o logs/tutel-13b-16e-32l-16n-pp-%j.o
#SBATCH -e logs/tutel-13b-16e-32l-16n-pp-%j.e
#SBATCH -t 00:30:00
#SBATCH --gpus-per-node 8
##SBATCH -p testing
##SBATCH -q debug
##SBATCH --ntasks-per-node=8
##SBATCH --exclusive
##SBATCH --cluster-constraint=green
#SBATCH -N 16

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

export PYTHON_EXE=/lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/kernel_env_6.3.1/bin/python
HOME=$PWD

'''
echo "-------------------------------------"
echo "Varying num_experts"
echo "-------------------------------------"

echo "L = 1, B = 16, E = 8"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE run_smore.py --batch_size=16 --dtype float16 --num_local_experts 1 --model_dim=5120 --hidden_size 20480 --num_layers 1 --num_steps 5 --num_tokens 2048 --use_2dh --a2a_ffn_overlap_degree 2 --top 2 

echo "L = 1, B = 16, E = 16"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE run_smore.py --batch_size=8 --dtype float16 --num_local_experts 2 --model_dim=5120 --hidden_size 20480 --num_layers 1 --num_steps 5 --num_tokens 2048 --use_2dh --a2a_ffn_overlap_degree 2 --top 2 

echo "L = 1, B = 16, E = 32"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE run_smore.py --batch_size=8 --dtype float16 --num_local_experts 4 --model_dim=5120 --hidden_size 20480 --num_layers 1 --num_steps 5 --num_tokens 2048 --use_2dh --a2a_ffn_overlap_degree 2 --top 2 
'''

echo "--------------------------------------"
echo "Varying TopK"
echo "--------------------------------------"

echo "L = 1, B = 16, E = 16, k = 2"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE run_smore_pp_profile.py --batch_size=16 --dtype float16 --num_local_experts 2 --model_dim=5120 --hidden_size 20480 --num_layers 16 --num_steps 5 --num_tokens 2048 --use_2dh --a2a_ffn_overlap_degree 2 --top 2 --ep_size 8 --pp_size 16 --num_pipeline_stages 16 --profile_location prof_e16_k2_l16 --num_microbatches 16


echo "L = 1, B = 16, E = 16, k = 4"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE run_smore_pp_profile.py --batch_size=16 --dtype float16 --num_local_experts 2 --model_dim=5120 --hidden_size 20480 --num_layers 16 --num_steps 5 --num_tokens 2048 --use_2dh --a2a_ffn_overlap_degree 2 --top 4 --ep_size 8 --pp_size 16 --num_pipeline_stages 16 --profile_location prof_e16_k4_l16 --num_microbatches 16

echo "L = 1, B = 16, E = 16, k = 8"
time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE run_smore_pp_profile.py --batch_size=8 --dtype float16 --num_local_experts 2 --model_dim=5120 --hidden_size 20480 --num_layers 16 --num_steps 5 --num_tokens 2048 --use_2dh --a2a_ffn_overlap_degree 2 --top 8 --ep_size 8 --pp_size 16 --num_pipeline_stages 16 --profile_location prof_e16_k8_l16 --num_microbatches 16


