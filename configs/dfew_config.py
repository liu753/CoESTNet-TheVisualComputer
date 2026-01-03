# configs/dfew_config.py
from .base_config import BaseConfig


class DFEWConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        # 数据集参数
        self.data_root = "D:\liu\python\cnn-transformer\dataset\DFEW"
        self.num_classes = 7  # DFEW有7种基本情绪
        self.sequence_length = 16  # 固定16帧

        # 训练参数
        self.num_epochs = 100
        self.learning_rate = 0.0001
        self.weight_decay = 1e-4
        self.dropout_rate = 0.6
        self.batch_size = 8
        self.scheduler_step = 15
        self.scheduler_gamma = 0.5
        self.scheduler_patience = 5  # 学习率调度耐心
        self.scheduler_factor = 0.5  # 学习率下降因子
        self.early_stop_patience=15

        # 交叉验证参数
        self.num_folds = 5

        # Transformer特定配置
        self.early_stop_patience = 10
        self.print_freq = 100  # 打印频率
        self.gradient_clip = True
        self.max_grad_norm = 1.0

        # 注意力机制相关
        self.use_attention_regularization = True
        self.attention_reg_weight = 0.01

        # DFEW情绪映射（与官方编号一致）
        self.emotion_map = {
            'Happy': 0,  # 原编号1
            'Sad': 1,  # 原编号2
            'Neutral': 2,  # 原编号3
            'Angry': 3,  # 原编号4
            'Surprise': 4,  # 原编号5
            'Disgust': 5,  # 原编号6
            'Fear': 6  # 原编号7
        }

        # DFEW特定路径
        self.image_root = f"{self.data_root}/clip_224x224_16f"
        self.label_root = f"{self.data_root}/EmoLabel_DataSplit"