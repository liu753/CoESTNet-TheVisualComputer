Enhancing Dynamic Facial Expression Recognition through Cooperative Spatio-Temporal Feature Learning
Paper Information
Status: Submitted to The Visual Computer journal (Under Review)
Title: Enhancing Dynamic Facial Expression Recognition through Cooperative Spatio-Temporal Feature Learning

Environment Requirements
Python: 3.8+

PyTorch: 1.9.0+

CUDA: 11.1+ (Recommended)

Dataset Preparation
DFEW Dataset Download and Processing
Visit Official Website: DFEW Dataset Official Website

Download Official 16-Frame Version: Apply and download the dataset according to official instructions

Place Data in the dataset folder

Pretrained Weights
Pretrained weights ： https://download.pytorch.org/models/resnet18-f37072fd.pth


1. Configuration Check
Ensure paths in configs/dfew_config.py are correct:
data_root = "D:/liu/python/cnn-transformer/data/DFEW"  # Modify to your DFEW dataset path
checkpoint_dir = "./checkpoints"  # Checkpoint save directory

2. Start Training
Run the main training script:
python train_enhanced_res_dfew.py

3. Training Parameters (According to Paper Settings)
Optimizer: AdamW (β₁=0.9, β₂=0.999, weight_decay=0.01)

Learning Rate: 0.0001 (Cosine annealing scheduling)

Loss Function: Focal Loss (γ=2.0) + Class weights

Training Epochs: 100 epochs

Batch Size: 32

Gradient Clipping: max_norm=1.0

Dropout Rate: 0.5 (Classifier)

Frozen Layers: First 2 network blocks

4. Training Process Monitoring
During training, the following will be displayed:

Training/validation loss and accuracy per epoch

Learning rate changes

Overfitting monitoring

Best model saving

🔬 Training Strategies
5-Fold Cross Validation: Ensures result reliability

Class Balancing: Weight adjustment based on sample count

Regularization: Dropout + Gradient clipping to prevent overfitting

Early Stopping: Prevents over-training

📈 Evaluation Metrics
Weighted Accuracy Rate (WAR): Overall classification accuracy

Unweighted Accuracy Rate (UAR): Average recall rate per category

Confusion Matrix: Detailed classification performance analysis

📄 License
This project is for academic research only. Dataset usage must comply with the official DFEW agreement.

This project supports the experimental implementation of the paper " Enhancing Dynamic Facial Expression Recognition through Cooperative Spatio-Temporal Feature Learning"