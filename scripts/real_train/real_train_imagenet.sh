# conda activate nb301es
# python evolution_search.py --ss nb301 --gpu 1 --nm TER --log_freq 1

#!/bin/bash

echo "Starting experiments..."

archs=(
# "normal=[('dil_conv_5x5',0),('sep_conv_5x5',1),('skip_connect',0),('skip_connect',1),('sep_conv_3x3',1),('sep_conv_5x5',3),('sep_conv_5x5',1),('sep_conv_5x5',3)],reduce=[('max_pool_3x3',0),('skip_connect',1),('sep_conv_3x3',0),('sep_conv_5x5',1),('skip_connect',0),('max_pool_3x3',1),('sep_conv_3x3',0),('sep_conv_5x5',1)]" # 94.80% √
# "normal=[('sep_conv_5x5',0),('sep_conv_5x5',1),('skip_connect',0),('skip_connect',1),('sep_conv_3x3',1),('sep_conv_5x5',3),('sep_conv_5x5',1),('sep_conv_5x5',3)],reduce=[('skip_connect',0),('max_pool_3x3',1),('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('skip_connect',1),('dil_conv_3x3',0),('sep_conv_5x5',1)]" # 94.89% √
# "normal=[('sep_conv_5x5',0),('sep_conv_3x3',1),('skip_connect',0),('skip_connect',1),('sep_conv_3x3',1),('sep_conv_5x5',3),('sep_conv_5x5',1),('dil_conv_5x5',3)],reduce=[('sep_conv_5x5',0),('skip_connect',1),('dil_conv_5x5',0),('sep_conv_3x3',1),('skip_connect',0),('dil_conv_5x5',1),('sep_conv_3x3',0),('dil_conv_3x3',1)]" # 94.58% w/o pool √
# "normal=[('sep_conv_3x3',0),('sep_conv_5x5',1),('skip_connect',0),('skip_connect',1),('dil_conv_5x5',1),('sep_conv_5x5',3),('sep_conv_5x5',1),('sep_conv_5x5',3)],reduce=[('sep_conv_5x5',0),('skip_connect',1),('sep_conv_5x5',0),('dil_conv_5x5',1),('skip_connect',0),('sep_conv_5x5',1),('dil_conv_5x5',0),('dil_conv_3x3',1)]" # 94.58% w/o pool √ √(early stop)
# "normal=[('dil_conv_5x5',0),('sep_conv_5x5',1),('skip_connect',0),('skip_connect',1),('sep_conv_5x5',1),('sep_conv_5x5',3),('sep_conv_5x5',1),('sep_conv_5x5',3)],reduce=[('skip_connect',0),('sep_conv_3x3',1),('sep_conv_5x5',0),('dil_conv_3x3',1),('dil_conv_3x3',0),('skip_connect',1),('sep_conv_3x3',0),('sep_conv_5x5',1)]" # 94.66% w/o pool √
# "normal=[('sep_conv_5x5',0),('sep_conv_5x5',1),('dil_conv_5x5',0),('sep_conv_5x5',1),('skip_connect',0),('skip_connect',1),('sep_conv_5x5',1),('sep_conv_5x5',4)],reduce=[('dil_conv_5x5',0),('sep_conv_5x5',1),('skip_connect',0),('sep_conv_3x3',1),('dil_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('dil_conv_5x5',1)]" # 94.64% w/o pool √
# "normal=[('skip_connect',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_3x3',0),('skip_connect',1),('dil_conv_5x5',1),('sep_conv_5x5',4)],reduce=[('sep_conv_3x3',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('dil_conv_5x5',1),('skip_connect',0),('sep_conv_3x3',1),('sep_conv_5x5',0),('skip_connect',1)]" # 94.66% w/o pool √
# "normal=[('sep_conv_3x3',0),('dil_conv_5x5',1),('skip_connect',0),('skip_connect',1),('sep_conv_3x3',1),('sep_conv_5x5',3),('dil_conv_5x5',1),('sep_conv_3x3',3)],reduce=[('skip_connect',0),('skip_connect',1),('sep_conv_5x5',0),('sep_conv_3x3',1),('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('sep_conv_5x5',1)]" # 94.71% w/o pool √
# "normal=[('sep_conv_3x3',0),('sep_conv_5x5',1),('skip_connect',0),('skip_connect',1),('sep_conv_5x5',1),('sep_conv_5x5',3),('dil_conv_3x3',1),('sep_conv_5x5',3)],reduce=[('skip_connect',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('sep_conv_5x5',1),('dil_conv_5x5',0),('skip_connect',1),('dil_conv_5x5',0),('sep_conv_5x5',1)]" # 94.75% w/o pool √
# "normal=[('skip_connect',0),('sep_conv_3x3',1),('sep_conv_3x3',0),('sep_conv_3x3',1),('sep_conv_5x5',0),('sep_conv_5x5',2),('sep_conv_5x5',2),('sep_conv_5x5',3)],reduce=[('sep_conv_3x3',0),('sep_conv_5x5',1),('dil_conv_5x5',0),('dil_conv_3x3',2),('sep_conv_5x5',0),('dil_conv_5x5',1),('dil_conv_5x5',0),('sep_conv_5x5',1)]" # zcpt-2-7 √
# "normal=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('skip_connect',1),('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('sep_conv_5x5',1)],reduce=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',1),('sep_conv_5x5',2),('sep_conv_5x5',0),('skip_connect',1),('sep_conv_5x5',0),('sep_conv_3x3',1)]" # 94.67% az_nas
# "normal=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('sep_conv_5x5',2),('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('skip_connect',1)],reduce=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_5x5',0),('skip_connect',1),('sep_conv_5x5',1),('sep_conv_5x5',4)]" # 94.59% vkdnw
"normal=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_3x3',1),('sep_conv_5x5',2),('sep_conv_5x5',2),('sep_conv_3x3',3),('sep_conv_5x5',1),('sep_conv_3x3',4)],reduce=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_3x3',0),('sep_conv_3x3',2),('sep_conv_3x3',0),('sep_conv_5x5',1),('sep_conv_5x5',1),('sep_conv_3x3',4)]" # 93.70% NEAR
)
seeds=(42)
available_gpus=(5)  # available GPU list
gpu_count=${#available_gpus[@]}  # GPU number
max_processes=$((1 * gpu_count))  # maximum number of concurrent processes

# Traverse all combinations
for seed in "${seeds[@]}"; do
    for arch in "${archs[@]}"; do
        # Count the number of tasks on each GPU and select the least busy GPU
        while [ $(jobs -r | wc -l) -ge $max_processes ]; do
            sleep 1
        done
        declare -A gpu_tasks
        for g in "${available_gpus[@]}"; do
            gpu_tasks["gpu$g"]=0
        done    
        for pid in $(jobs -p); do
            gpu_used=$(ps -o args= $pid | sed -n 's/.*--gpu \([0-9]\+\).*/\1/p')
            if [ -n "$gpu_used" ]; then
                ((gpu_tasks["gpu$gpu_used"]++))
            fi
        done
        min_tasks=9999
        for g in "${available_gpus[@]}"; do
            if [ ${gpu_tasks["gpu$g"]} -lt $min_tasks ]; then
                min_tasks=${gpu_tasks["gpu$g"]}
                gpu=$g
            fi
        done
        # end

        python darts_master/cnn/train_imagenet.py --gpu $gpu --arch $arch --seed $seed &
    done
done

# Wait for all background tasks to complete
wait

echo "All experiments completed!"

# conda activate TER-NAS
# bash scripts/real_train/real_train_imagenet.sh