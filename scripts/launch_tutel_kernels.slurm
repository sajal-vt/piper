#!/bin/bash

#SBATCH -A stf218
#SBATCH -J moe-nas-1N 
#SBATCH -o logs/tutel-13b-8e-%j.o
#SBATCH -e logs/tutel-13b-8e-%j.e
#SBATCH -t 00:05:00
#SBATCH --gpus-per-node 1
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
echo "total ranks = "$ranks_total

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

export NUM_GPUS=8

export PYTHON_EXE=/lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/moe_env_6.3.1/bin/python

#time srun -u -n$NUM_GPUS -c2 --ntasks-per-node=$NUM_GPUS --gpus-per-node=$NUM_GPUS $PYTHON_EXE nccl_all_to_all_v.py
python3 -m torch.distributed.run --nproc_per_node=8 -m tutel.examples.bandwidth_test --size_mb=256
python3 -m tutel.examples.helloworld --dtype=float32
python3 -m tutel.examples.helloworld --dtype=float32 --use_tensorcore
python3 -m tutel.examples.helloworld_custom_gate_expert --batch_size=16
TUTEL_GLOBAL_TIMEOUT_SEC=60 python3 -m torch.distributed.run --nproc_per_node=8 -m tutel.examples.helloworld --use_tensorcore

python3 -m tutel.examples.helloworld --dtype=float16
python3 -m tutel.examples.helloworld --dtype=float16 --use_tensorcore
python3 -m torch.distributed.run --nproc_per_node=2 --master_port=7340 -m tutel.examples.nccl_all_to_all_v
python3 -m torch.distributed.run --nproc_per_node=2 --master_port=7340 -m tutel.examples.nccl_all_gather_v

#time srun -u -n$ranks_total -c2 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE run_smore.py --batch_size=1 --dtype float16 --num_local_experts 1 --model_dim=5120 --hidden_size 20480 --num_layers 40 --num_steps 5 --num_tokens 2048 --use_2dh --a2a_ffn_overlap_degree 2 --top 2

#echo "Running second time with overlap degree 4"
#time srun -u -n$ranks_total -c2 --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest $PYTHON_EXE run_smore.py --batch_size=16 --dtype float16 --num_local_experts 2 --model_dim=4096 --hidden_size 16384 --num_layers 4 --num_steps 5 --num_tokens 2048 --use_2dh --a2a_ffn_overlap_degree 4
