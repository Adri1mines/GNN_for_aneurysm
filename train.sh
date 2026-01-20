#!/bin/bash

# 1. On s'assure que Python regarde dans le dossier actuel
export PYTHONPATH=$PYTHONPATH:.

# 2. La commande (j'ai retiré les espaces risqués après les backslashes)
python -m graphphysics.train \
  --project_name=idsc_26 \
  --training_parameters_path=training_config/aneurysm.json \
  --num_epochs=20 \
  --init_lr=0.001 \
  --batch_size=1 \
  --warmup=1500 \
  --num_workers=0 \
  --prefetch_factor=0 \
  --model_save_name=model \
  --use_previous_data \
  --previous_data_start=4 \
  --previous_data_end=7
