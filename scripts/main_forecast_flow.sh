all_models=("iTransformer")

GPU=0

root_path=./data

seeds=(2025)

datasets=("Environment")

prior_weight=0.5
text_emb=12
pred_lengths=(48)

for seed in "${seeds[@]}"
do
    for model_name in "${all_models[@]}"
    do
        for dataset in "${datasets[@]}"
        do
            data_path=${dataset}.csv
            model_id=$(basename ${root_path})

            for pred_len in "${pred_lengths[@]}"
            do
                echo "Running Date Prior + Gaussian + Conditional Flow model $model_name with root $root_path, data $data_path, and pred_len $pred_len"
                CUDA_VISIBLE_DEVICES=${GPU} python -u run.py \
                    --task_name long_term_forecast \
                    --is_training 1 \
                    --root_path $root_path \
                    --data_path $data_path \
                    --model_id ${model_id}_${seed}_24_${pred_len}_date_prob_flow \
                    --model $model_name \
                    --data custom \
                    --seq_len 24 \
                    --label_len 12 \
                    --pred_len $pred_len \
                    --text_emb $text_emb \
                    --des ExpDateProbFlow \
                    --seed $seed \
                    --prior_weight $prior_weight \
                    --save_name result_environment_itransformer_gpt2_date_prob_flow \
                    --llm_model GPT2 \
                    --huggingface_token NA \
                    --train_epochs 5 \
                    --patience 5 \
                    --use_date_prior \
                    --use_prob_head \
                    --use_flow_head \
                    --flow_on_residual \
                    --flow_detach_mu \
                    --flow_layers 4 \
                    --flow_hidden_dim 256 \
                    --flow_loss_weight 0.01 \
                    --mse_loss_weight 1.0 \
                    --gaussian_loss_weight 0.0 \
                    --flow_sample_num 20 \
                    --flow_use_zero_sample
            done
        done
    done
done
