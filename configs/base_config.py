from dataclasses import dataclass
import torch

@dataclass
class BaseConfig:
    device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_workers: int = 4
    print_freq: int = 20

    checkpoint_dir: str = 'D:\liu\python\cnn-transformer\checkpoints'
    log_dir: str = 'D:\liu\python\cnn-transformer\logs'