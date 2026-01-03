# train_enhanced_res_dfew.py
import gc
import os
import sys
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from sklearn.utils.class_weight import compute_class_weight

from models.focal_loss import FocalLoss
from trainers.EnhancedTransformerTrainer import EnhancedTransformerTrainer

sys.path.append('..')

from configs.dfew_config import DFEWConfig
from data.dfew_loader import DFEWDatasetSequence
from models.enhanced_resnet18 import OptimizedTransformerModel
from data.data_loader import get_train_transform, get_val_transform


def calculate_class_weights(dataset):
    """计算类别权重"""
    # 处理DFEWDatasetSequence包装器
    if hasattr(dataset, 'base_dataset'):
        labels = dataset.base_dataset.labels
    else:
        labels = dataset.labels

    # 调试信息 - 先看看数据情况
    labels_array = np.array(labels)
    unique_classes = np.unique(labels_array)

    class_weights = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
    class_weights = np.clip(class_weights, 1.0, 5.0)  # 限制最大权重
    print(f"类别权重: {class_weights}")
    # 确保权重数量与类别数匹配
    assert len(class_weights) == len(unique_classes), f"权重数{len(class_weights)} != 类别数{len(unique_classes)}"
    return torch.tensor(class_weights, dtype=torch.float32)


def train_single_fold(config, fold):
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    # 数据加载 - 使用16帧序列（不需要改动）
    train_dataset = DFEWDatasetSequence(
        data_root=config.data_root,
        sequence_length=config.sequence_length,
        transform=get_train_transform(),
        fold=fold,
        split='train'
    )

    test_dataset = DFEWDatasetSequence(
        data_root=config.data_root,
        sequence_length=config.sequence_length,
        transform=get_val_transform(),
        fold=fold,
        split='test'
    )


    # 计算类别权重
    class_weights = calculate_class_weights(train_dataset).to(config.device)

    # 2. 使用Focal Loss结合类别权重（不是替换！）
    criterion = FocalLoss(alpha=class_weights, gamma=2.0, reduction='mean')
    print(f"使用Focal Loss + 类别权重: gamma=2.0, 类别权重={class_weights.cpu().numpy()}")

    # 划分训练/验证集 (90/10)
    train_size = int(0.9 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )


    train_loader = DataLoader(train_subset, batch_size=config.batch_size,
                              shuffle=True, num_workers=config.num_workers)
    val_loader = DataLoader(val_subset, batch_size=config.batch_size,
                            shuffle=False, num_workers=config.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size,
                             shuffle=False, num_workers=config.num_workers)
    # 在创建train_loader后添加：
    for inputs, labels in train_loader:
        print(f"输入形状: {inputs.shape}")
        print(f"标签: {labels[:10]}")  # 前10个标签
        break  # 只看第一个batch

    print(f"训练集: {len(train_subset)} 样本")
    print(f"验证集: {len(val_subset)} 样本")
    print(f"测试集: {len(test_dataset)} 样本")

    # 使用单模块模型
    model = OptimizedTransformerModel(
        num_classes=config.num_classes,
        weights_path=r"D:\liu\python\cnn-transformer\weights\resnet18-f37072fd.pth",
        dropout_rate=0.6,#0.6
        freeze_until_layer = 2
    ).to(config.device)

    # 创建优化器和学习率调度器 - 移到train_and_test方法外
    optimizer = torch.optim.AdamW(  # 改用AdamW，更适合Transformer
        model.parameters(),
        lr=0.0001,  # 降低学习率
        weight_decay=0.01,  # 增加权重衰减防止过拟合
        betas=(0.9, 0.999)
    )

    # 关键修改3：更温和的学习率调度
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=100,  # 100个epoch
        eta_min=1e-6  # 最小学习率
    )
    # 添加梯度裁剪
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    trainer = EnhancedTransformerTrainer(config, model, criterion, optimizer, scheduler)

    # 训练循环
    best_acc = 0.0
    patience_counter = 0

    # 新增：简单的损失记录
    loss_history = {
        'epochs': [],
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': [],
        'learning_rates': []
    }

    # 正常训练循环
    for epoch in range(1, config.num_epochs + 1):
        train_loss, train_acc = trainer.train_epoch(train_loader, epoch)
        val_loss, val_acc = trainer.validate(val_loader)


        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # 记录每一轮的结果
        loss_history['epochs'].append(epoch)
        loss_history['train_loss'].append(train_loss)
        loss_history['val_loss'].append(val_loss)
        loss_history['train_acc'].append(train_acc)
        loss_history['val_acc'].append(val_acc)
        loss_history['learning_rates'].append(current_lr)

        # 同时更新trainer的history（保持兼容性）
        trainer.history['train_loss'].append(train_loss)
        trainer.history['train_acc'].append(train_acc)
        trainer.history['val_loss'].append(val_loss)
        trainer.history['val_acc'].append(val_acc)



        print(f'Epoch: {epoch}/{config.num_epochs} | '
              f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | '
              f'Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | '
              f'LR: {current_lr:.2e} | ')

        # 在它后面添加过拟合监控：
        overfit_gap = train_acc - val_acc  # 训练-验证准确率差距
        loss_gap = val_loss - train_loss  # 验证-训练损失差距

        # 如果过拟合严重，加速早停
        if overfit_gap > 15:  # 如果准确率差距大于15%
            print(f"警告：可能过拟合，准确率差距: {overfit_gap:.2f}%")
            patience_counter += 2  # 加速早停

        # 早停机制
        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            trainer.save_checkpoint(epoch, best_acc, f'dfew_fold{fold}')
            print(f'>>> 保存最佳模型，准确率: {val_acc:.2f}%')
        else:
            patience_counter += 1

        if patience_counter >= config.early_stop_patience:
            print(f"早停触发!")
            break

    # 测试
    test_acc, preds, labels = trainer.test(test_loader, detailed_report=True)

    return test_acc, loss_history  # 返回损失历史



def main():
    config = DFEWConfig()

    print(f"使用设备: {config.device}")

    torch.manual_seed(42)
    np.random.seed(42)

    fold_results = []
    all_histories = []

    for fold in range(1, 6):  # 5折交叉验证
        test_acc, history = train_single_fold(config, fold)
        fold_results.append(test_acc)
        all_histories.append(history)

        torch.cuda.empty_cache()
        gc.collect()

    # 输出最终结果
    print(f"\n5折交叉验证结果:")
    for i, acc in enumerate(fold_results):
        print(f"第 {i + 1} 折: {acc:.2f}%")

    mean_acc = np.mean(fold_results)
    std_acc = np.std(fold_results)
    print(f"平均准确率: {mean_acc:.2f}% ± {std_acc:.2f}%")


if __name__ == '__main__':
    main()