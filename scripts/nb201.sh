#!/bin/bash

echo "Starting experiments..."

nas_methods=('ER' 'ER+conn' 'ER+dist' 'ER+PR' 'ER+deg')
# nas_methods=('az_nas' 'vkdnw')
# nas_methods=('ER+deg')
# nas_methods=('vkdnw')
# search_spaces=('tss' 'sss')  # Search space array
search_spaces=('tss')  # Search space array
# search_spaces=('sss')  # Search space array
# datasets=('cifar10' 'cifar100' 'ImageNet16-120')  # All datasets
datasets=('cifar10')  # Representative datasets
# datasets=('cifar10' 'cifar100')  # Representative datasets
# datasets=('cifar100' 'ImageNet16-120')  # Rest datasets
available_gpus=(0 1 2)  # available GPU list
# batch_sizes=(16)
batch_sizes=(4 8 32 64 128)
gpu_count=${#available_gpus[@]}  # GPU number
max_processes=$((1 * gpu_count))  # maximum number of concurrent processes

# sleep 2h # Use with caution!!! Otherwise it will be hard to turn off
# Traverse all combinations
for nm in "${nas_methods[@]}"; do
    for ss in "${search_spaces[@]}"; do
        for ds in "${datasets[@]}"; do
            for bs in "${batch_sizes[@]}"; do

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

                python nats.py --gpu $gpu --bs $bs --nm $nm --at $ss --ds $ds --seed 42 &
                # python nb201.py --gpu $gpu --bs $bs --nm $nm --ds $ds --seed 42 &

            done
        done
    done
done

# Wait for all background tasks to complete
wait

echo "All experiments completed!"

# bash scripts/nb201.sh