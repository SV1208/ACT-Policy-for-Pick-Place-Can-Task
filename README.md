# ACT Policy for Pick-Place Can Task

[![Video](https://img.youtube.com/vi/ONxy0XsyG9Q/0.jpg)](https://www.youtube.com/watch?v=ONxy0XsyG9Q)

This project implements the **Action Chunking with Transformers (ACT)** policy for robotic manipulation, specifically trained on the PickPlaceCan task from the robosuite environment.

### Note: I have not implemented the ensembling thing they are doing in the paper

## Overview

ACT is a transformer-based imitation learning approach that predicts sequences of actions (action chunks) from observation sequences. Instead of predicting one action at a time, the model predicts multiple future actions in a single forward pass, which can improve policy stability and performance.

### Key Features

- **Transformer-based Architecture**: Uses a transformer encoder-decoder architecture to process observations and generate action sequences
- **Action Chunking**: Predicts multiple actions in chunks rather than single actions
- **Imitation Learning**: Trained on demonstration data from the robomimic dataset
- **Robosuite Integration**: Evaluated on the PickPlaceCan manipulation task with the Panda robot

## Project Structure

```
.
├── main.ipynb              # Main training and evaluation notebook
├── low_dim_v15.hdf5        # RoboMimic demonstration dataset
├── best_act_model.pt       # Best trained model weights
└── README.md               # This file
```

## Requirements

- Python 3.8+
- PyTorch (with CUDA support recommended)
- h5py
- robosuite
- robomimic (for data)
- numpy
- matplotlib

## Installation

1. Install "PyTorch" as per your system configuration, I am using PyTorch Version: "2.10.0+cu128"

2. Install other dependencies:
```bash
pip install h5py robosuite numpy matplotlib
```

3. Unzip, and Place the demonstration dataset `low_dim_v15.hdf5` in the project directory.

## Usage

### Training

Open and run `main.ipynb` in Jupyter. The notebook includes:

1. **Dataset Loading**: Loads the RoboMimic demonstration data
2. **Model Definition**: Defines the ACTPolicy architecture
3. **Training Loop**: Trains the model for 100 epochs with validation
4. **Checkpointing**: Saves the best model and periodic checkpoints

Key hyperparameters:
- `obs_horizon`: 10 (observation history length)
- `chunk_size`: 20 (number of actions to predict)
- `d_model`: 256 (transformer hidden dimension)
- `nhead`: 8 (number of attention heads)
- `num_layers`: 4 (number of encoder/decoder layers)
- `batch_size`: 256
- `epochs`: 100

### Evaluation

The notebook includes an evaluation section that:
- Loads the trained model
- Runs 30 episodes in the PickPlaceCan environment
- Replans every 5 steps using the model predictions
- Reports success rate and step counts

## Model Architecture

### ACTPolicy

The model consists of:

- **Observation Projection**: Projects observation features to the transformer dimension
- **Positional Encoding**: Learnable positional embeddings for observations
- **Transformer Encoder**: Encodes the observation sequence
- **Action Queries**: Learnable query embeddings for action prediction
- **Transformer Decoder**: Decodes queries using encoder memory to predict actions
- **Action Head**: Linear layer mapping to action dimensions

### Observation Features (23-dim)

- Object state: 14-dim
- End-effector position: 3-dim
- End-effector orientation (quaternion): 4-dim
- Gripper position: 2-dim

### Action Output (7-dim)

Panda robot control: 7 joint angles

## Results

Training converges to a low validation loss (~0.016-0.020) after ~80 epochs. The model demonstrates good generalization with the training and validation curves showing consistent improvement.

![Training Curve](act_training_curve.png)

Evaluation typically achieves:
- High success rate (>90%) on PickPlaceCan task
- Completes episodes in 200-400 steps

## References

- **ACT Paper**: [Action Chunking with Transformers](https://arxiv.org/abs/2304.13705) by Zhao et al.
- **RoboMimic**: Dataset and tools for robotic imitation learning
- **RoboSuite**: Simulation platform for robotic manipulation
- **Transformers**: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

## Notes

- The model performs better with frequent replanning (every 5 steps) rather than executing full chunks
- The observation horizon of 10 steps provides sufficient temporal context for the transformer
- The action chunk size of 20 balances between planning ahead and execution flexibility

## License

This project is based on demonstration data from the RoboMimic dataset. Refer to robomimic and robosuite repositories for license information.
