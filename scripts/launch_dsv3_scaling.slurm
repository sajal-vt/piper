#!/bin/bash

#SBATCH -A stf218
#SBATCH -J ds-scaling 
#SBATCH -o logs/sota-deepseek-v3-32n-32l-s-4096-%j.o
#SBATCH -e logs/sota-deepseek-v3-32n-32l-s-4096-%j.e
#SBATCH -t 01:00:00
#SBATCH --gpus-per-node 8
#SBATCH -p testing
##SBATCH -q debug
##SBATCH --ntasks-per-node=8
##SBATCH --exclusive
##SBATCH --cluster-constraint=green
#SBATCH -N 32
#SBATCH --mem=0

export OMP_NUM_THREADS=4
set +x

source /lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/set_env_tutel.sh

# rocprof system profiler
module load rocprofiler-systems
export ROCPROFSYS_OUTPUT_PATH=/lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/tutel_examples/rocprofsys_output
export ROCPROFSYS_OUTPUT_PREFIX="%rank%" 

export CUDA_DEVICE_MAX_CONNECTIONS=1
export HF_HOME=/lustre/orion/stf218/proj-shared/sajal/
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_DATASETS_OFFLINE=0

ranks_per_node=8
gpus_per_rank=$((8/$ranks_per_node))
ranks_total=$(($ranks_per_node*$SLURM_JOB_NUM_NODES))
echo "total ranks = " $ranks_total

export all_proxy=socks://proxy.ccs.ornl.gov:3128/
export ftp_proxy=ftp://proxy.ccs.ornl.gov:3128/
export http_proxy=http://proxy.ccs.ornl.gov:3128/
export https_proxy=http://proxy.ccs.ornl.gov:3128/
export no_proxy='localhost,127.0.0.0/8,*.ccs.ornl.gov'
export LOCAL_SIZE=8  # Set to number of GPUs per node

PYTORCH_HIP_ALLOC_CONF="expandable_segments:True,max_split_size_mb:512,garbage_collection_threshold:0.5"
# In your job script, before srun:
export HSA_ENABLE_SDMA=0
export PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:512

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

#export PYTHON_EXE=/lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/moe_env_6.3.1/bin/python
export PYTHON_EXE=python

mkdir -p /lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/tutel_examples/rocprofsys_output

for MBS in 1 2; do
  for pp in 8 16 32; do
     ep=$((ranks_total/pp))
     number_microbatches=$((pp * 4))
     batch_size=$((pp * 4 * MBS))
     local_experts=$((256 / ep))
     #local_experts=1
     echo "=================================================================="
     echo "Running with MBS=${MBS}, pp=${pp}, ep=${ep}, local_experts=${local_experts}"
     echo "=================================================================="
     

     time srun -n$ranks_total --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest \
       python run_sota_pp_full_ckpt.py \
       --batch_size=${batch_size} \
       --dtype float16 \
       --num_local_experts ${local_experts} \
       --model_dim 7168 \
       --hidden_size 2048 \
       --num_layers 32 \
       --num_steps 5 \
       --num_tokens 2048 \
       --a2a_ffn_overlap_degree 4 \
       --top 8 \
       --num_attention_heads 56 \
       --l_aux_wt 0.01 \
       --ep_size ${ep} \
       --pp_size ${pp} \
       --num_microbatches ${number_microbatches} \
       --num_pipeline_stages ${pp} \
       --checkpoint_activation
  done
done

