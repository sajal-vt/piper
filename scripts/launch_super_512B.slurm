#!/bin/bash

#SBATCH -A stf218
#SBATCH -J pipette 
#SBATCH -o new_logs/super-64L-64N-full-act-%j.o
#SBATCH -e new_logs/super-64L-64N-full-act-%j.e
#SBATCH -t 00:30:00
#SBATCH --gpus-per-node 8
#SBATCH -p testing
##SBATCH -q debug
##SBATCH --ntasks-per-node=8
##SBATCH --exclusive
##SBATCH --cluster-constraint=green
#SBATCH -N 64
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
echo "total ranks = "-$ranks_total

export all_proxy=socks://proxy.ccs.ornl.gov:3128/
export ftp_proxy=ftp://proxy.ccs.ornl.gov:3128/
export http_proxy=http://proxy.ccs.ornl.gov:3128/
export https_proxy=http://proxy.ccs.ornl.gov:3128/
export no_proxy='localhost,127.0.0.0/8,*.ccs.ornl.gov'
export LOCAL_SIZE=8  # Set to number of GPUs per node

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

#export PYTHON_EXE=/lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/moe_env_6.3.1/bin/python
export PYTHON_EXE=python

mkdir -p /lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/tutel_examples/rocprofsys_output


#export TUTEL_MAX_A2A_BUFFER_GB=1.5
#export PYTORCH_NO_CUDA_MEMORY_CACHING=1
#export PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:512

export HSA_ENABLE_SDMA=0
export PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:512
# RCCL routing over Slingshot
export NCCL_NET_GDR_LEVEL=PHB
export NCCL_CROSS_NIC=1
export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3

# Cap the MR registration cache before it hits the kdreg2 limit
export FI_MR_CACHE_MAX_COUNT=524288
export FI_MR_CACHE_MONITOR=kdreg2          # already set, keep it

# CXI tuning for large-scale message matching
export FI_CXI_RX_MATCH_MODE=software
export FI_CXI_OFLOW_BUF_SIZE=8388608
export FI_CXI_DEFAULT_CQ_SIZE=131072

# Disable MIOpen kernel cache (avoids file locking issues at scale)
export MIOPEN_DISABLE_CACHE=1

# Total GPUs = 160
# PP = 8, 16, 32
# EP = 32, 16, 8

srun -n1 --ntasks-per-node=1 bash -c \
  "cat /sys/fs/cgroup/memory/memory.limit_in_bytes && \
   cat /sys/fs/cgroup/memory/memory.memsw.limit_in_bytes"


# Let NCCL pick the right algorithm per collective type
unset NCCL_ALGO

# Use all 4 Slingshot NICs to distribute A2A traffic
export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3

# Enable flight recorder to get actual stack traces next time
export TORCH_NCCL_TRACE_BUFFER_SIZE=1048576

# Increase A2A timeout headroom while debugging
export NCCL_TIMEOUT=1200

export TORCH_NCCL_DUMP_ON_TIMEOUT=1
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE=/tmp/nccl_debug_rank

#factor=8
for factor in 4 8; do
   for MBS in 1; do
     for pp in 32 64; do # ep = 8 4 
        ep=$((ranks_total/pp))
	echo "batch_size=${batch_size}, ep=${ep}, pp=${pp}, a2a_ffn_overlap_degree=${overlap_degree}"
	
	local_experts=$((256/ep))
	
        num_micro_batches=$((pp * factor))
	batch_size=$((MBS * pp * factor))

        time srun -n$ranks_total --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest \
          python remaster.py \
          --batch_size ${batch_size} \
          --dtype float16 \
          --num_local_experts ${local_experts} \
          --model_dim 7168 \
          --hidden_size 2560 \
          --num_layers 64 \
          --num_steps 5 \
          --num_tokens 4096 \
          --a2a_ffn_overlap_degree 4 \
	  --use_2dh \
          --top 8 \
          --num_attention_heads 56 \
	  --ep_size ${ep} \
	  --pp_size ${pp} \
	  --num_microbatches ${num_micro_batches} \
	  --num_pipeline_stages ${pp} \
	  --capacity_factor 1.00 \
	  --checkpoint_activation
    done
  done
done

