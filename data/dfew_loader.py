# data/dfew_loader.py
import os
from collections import defaultdict

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import numpy as np


class DFEWDataset(Dataset):
    """DFEW数据集加载器（使用clip_224x224_16f图像帧）"""

    def __init__(self, data_root, sequence_length=16, transform=None,
                 fold=1, split='train', emotion_map=None):
        self.data_root = data_root
        self.sequence_length = sequence_length
        self.transform = transform
        self.fold = fold
        self.split = split

        self.emotion_map = emotion_map or {
            'Happy': 0, 'Sad': 1, 'Neutral': 2, 'Angry': 3,
            'Surprise': 4, 'Disgust': 5, 'Fear': 6
        }

        self.number_to_emotion = {
            1: 'Happy', 2: 'Sad', 3: 'Neutral', 4: 'Angry',
            5: 'Surprise', 6: 'Disgust', 7: 'Fear'
        }

        self.image_paths = []  # 存储图像路径序列
        self.labels = []  # 存储标签
        self.video_ids = []  # 存储视频ID
        self.video_to_indices = defaultdict(list)  # 视频ID到样本索引的映射

        self._load_dataset()

    def _load_dataset(self):
        """加载DFEW数据集"""
        print(f"加载DFEW {self.split} 集，第 {self.fold} 折...")

        # 构建CSV文件路径
        csv_file = os.path.join(self.data_root, "EmoLabel_DataSplit",
                                f"{self.split}(single-labeled)", f"set_{self.fold}.csv")

        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"划分文件不存在: {csv_file}")

        # 读取CSV文件
        df = pd.read_csv(csv_file)
        print(f"从 {csv_file} 读取到 {len(df)} 个样本")

        # 处理每个样本
        valid_count = 0
        missing_count = 0

        for _, row in df.iterrows():
            # 获取视频ID并格式化为5位数（添加前导零）
            video_id_raw = str(row['video_name']).split('.')[0]  # 去除.mp4后缀

            # 将视频ID格式化为5位数（添加前导零）
            try:
                video_id = f"{int(video_id_raw):05d}"  # 例如: 2534 -> 02534
            except ValueError:
                print(f"警告: 无效的视频ID格式: {video_id_raw}")
                continue

            emotion_number = int(row['label'])

            if emotion_number in self.number_to_emotion:
                emotion = self.number_to_emotion[emotion_number]
                label = self.emotion_map[emotion]

                # 构建图像路径序列 - 图像从1开始编号到16
                frame_paths = []
                for frame_idx in range(1, self.sequence_length + 1):  # 从1到16
                    # 图像命名格式: 02534/1.jpg, 02534/2.jpg, ... 02534/16.jpg
                    frame_path = os.path.join(self.data_root, "clip_224x224_16f",
                                              video_id, f"{frame_idx}.jpg")
                    frame_paths.append(frame_path)
                # 检查第一帧是否存在（假设如果第一帧存在，其他帧也存在）
                if os.path.exists(frame_paths[0]):
                    self.image_paths.append(frame_paths)
                    self.labels.append(label)
                    self.video_ids.append(video_id)
                    self.video_to_indices[video_id].append(len(self.image_paths) - 1)
                    valid_count += 1
                else:
                    print(f"警告: 视频 {video_id} 的图像帧不存在")

        print(f"成功加载 {valid_count} 个有效样本")
        print(f"情绪分布: {np.bincount(self.labels)}")

    def get_video_info(self):
        """获取视频信息，用于划分数据集"""
        video_info = []
        for video_id, indices in self.video_to_indices.items():
            # 取第一个样本的标签作为该视频的标签（同一个视频的所有样本标签相同）
            label = self.labels[indices[0]]
            video_info.append({
                'video_id': video_id,
                'label': label,
                'sample_count': len(indices),
                'indices': indices
            })
        return video_info

    def get_video_ids(self):
        """获取所有唯一的视频ID"""
        return list(self.video_to_indices.keys())

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        frame_paths = self.image_paths[idx]
        label = self.labels[idx]

        frames = []
        for img_path in frame_paths:
            try:
                img = Image.open(img_path).convert('RGB')
                if self.transform:
                    img = self.transform(img)
                frames.append(img)
            except Exception as e:
                print(f"加载图像失败: {img_path}, 错误: {e}")
                # 返回空白图像作为替代
                blank_img = Image.new('RGB', (224, 224), color='black')
                if self.transform:
                    blank_img = self.transform(blank_img)
                frames.append(blank_img)

        frames = torch.stack(frames)  # [16, 3, H, W]
        return frames, label


class DFEWDatasetSequence(Dataset):
    """序列版本（用于Transformer）"""

    def __init__(self, data_root, sequence_length=16, transform=None, **kwargs):
        self.base_dataset = DFEWDataset(
            data_root, sequence_length, transform, **kwargs
        )

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        return self.base_dataset[idx]

    def get_video_info(self):
        """获取视频信息"""
        return self.base_dataset.get_video_info()

    def get_video_ids(self):
        """获取视频ID列表"""
        return self.base_dataset.get_video_ids()