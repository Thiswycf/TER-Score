#!/bin/bash

echo "Starting experiments..."

paths=(
# "/your_path/vscode/TER-NAS-1/Result/Real-Training/ImageNet1k/gt:94.097%/seed42/2025.07.15-19:11:24/best_model.pt"
"/home/usr_name/vscode/TER-NAS-1/Result/Real-Training/ImageNet1k/gt:94.605%/seed42/2025.10.11-13:53:41/best_model.pt"
)
seeds=(42)
available_gpus=(1)  # available GPU list
gpu_count=${#available_gpus[@]}  # GPU number
max_processes=$((1 * gpu_count))  # maximum number of concurrent processes

# Traverse all combinations
for seed in "${seeds[@]}"; do
    for path in "${paths[@]}"; do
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

        # python darts_master/cnn/train_imagenet.py --gpu $gpu --resume_path $path --seed $seed &
        python darts_master/cnn/train_imagenet3.py --gpu $gpu --resume_path $path --seed $seed &
        # python darts_master/cnn/train_imagenet4.py --gpu $gpu --resume_path $path --seed $seed &
    done
done

# Wait for all background tasks to complete
wait

echo "All experiments completed!"

# conda activate nb301es
# bash scripts/real_train/real_train_imagenet_resume.sh