# conda activate TER-NAS
# bash scripts/real_train/real_train.sh

#!/bin/bash

echo "Starting experiments..."

archs=(
# "normal=[('dil_conv_5x5',0),('sep_conv_5x5',1),('skip_connect',0),('skip_connect',1),('sep_conv_3x3',1),('sep_conv_5x5',3),('sep_conv_5x5',1),('sep_conv_5x5',3)],reduce=[('max_pool_3x3',0),('skip_connect',1),('sep_conv_3x3',0),('sep_conv_5x5',1),('skip_connect',0),('max_pool_3x3',1),('sep_conv_3x3',0),('sep_conv_5x5',1)]" # 94.80% accuracy
# "normal=[('sep_conv_5x5',0),('sep_conv_5x5',1),('skip_connect',0),('skip_connect',1),('sep_conv_3x3',1),('sep_conv_5x5',3),('sep_conv_5x5',1),('sep_conv_5x5',3)],reduce=[('skip_connect',0),('max_pool_3x3',1),('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('skip_connect',1),('dil_conv_3x3',0),('sep_conv_5x5',1)]" # 94.89% accuracy
# "normal=[('sep_conv_3x3',0),('sep_conv_5x5',1),('skip_connect',0),('skip_connect',1),('sep_conv_5x5',1),('sep_conv_5x5',3),('dil_conv_3x3',1),('sep_conv_5x5',3)],reduce=[('skip_connect',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('sep_conv_5x5',1),('dil_conv_5x5',0),('skip_connect',1),('dil_conv_5x5',0),('sep_conv_5x5',1)]" # 94.75% accuracy w/o pool √
# "normal=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('skip_connect',1),('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('sep_conv_5x5',1)],reduce=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',1),('sep_conv_5x5',2),('sep_conv_5x5',0),('skip_connect',1),('sep_conv_5x5',0),('sep_conv_3x3',1)]" # 94.67% accuracy az_nas
"normal=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('sep_conv_5x5',2),('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('skip_connect',1)],reduce=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('skip_connect',1),('sep_conv_5x5',1),('sep_conv_5x5',4)]" # 94.59% accuracy vkdnw
)

seeds=(42)
available_gpus=(6)  # available GPU list
gpu_count=${#available_gpus[@]}  # GPU number
max_processes=$((1 * gpu_count))  # maximum number of concurrent processes

# Traverse all combinations
for seed in "${seeds[@]}"; do
    for arch in "${archs[@]}"; do

        # Wait until the current number of processes is less than max_processes
        while [ $(jobs -r | wc -l) -ge $max_processes ]; do
            sleep 1
        done

        # Count the number of tasks on each GPU and select the least busy GPU
        declare -A gpu_tasks
        for g in "${available_gpus[@]}"; do
            gpu_tasks["gpu$g"]=0
        done    
        # Count the number of tasks currently on each GPU
        for pid in $(jobs -p); do
            gpu_used=$(ps -o args= $pid | sed -n 's/.*--gpu \([0-9]\+\).*/\1/p')
            if [ -n "$gpu_used" ]; then
                ((gpu_tasks["gpu$gpu_used"]++))
            fi
        done
        # Find the GPU with the least number of tasks
        min_tasks=9999
        for g in "${available_gpus[@]}"; do
            if [ ${gpu_tasks["gpu$g"]} -lt $min_tasks ]; then
                min_tasks=${gpu_tasks["gpu$g"]}
                gpu=$g
            fi
        done

        python darts_master/cnn/train.py --gpu $gpu --seed $seed --arch $arch &
    done
done

# Wait for all background tasks to complete
wait

echo "All experiments completed!"

# conda activate TER-NAS
# bash scripts/real_train/real_train.sh