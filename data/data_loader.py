# data/base_loader.py
import torchvision.transforms as transforms

#不变（训练数据增强，验证数据增强）


# def get_train_transform():
#     return transforms.Compose([
#         transforms.Resize((256, 256)),
#         transforms.RandomCrop((224, 224)),
#         transforms.RandomHorizontalFlip(p=0.5),
#         transforms.ColorJitter(
#             brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02
#         ),  # 轻度颜色扰动
#         transforms.RandomRotation(5),
#         transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
#         transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),  # 降低模糊强度
#         transforms.ToTensor(),
#         transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3)), # 新增
#         transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                              std=[0.229, 0.224, 0.225])
#     ])
# def get_train_transform():
#     return transforms.Compose([
#         transforms.Resize(256),
#         transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),  # 更激进的裁剪
#         transforms.RandomHorizontalFlip(p=0.5),
#         transforms.ColorJitter(
#             brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
#         ),
#         transforms.RandomRotation(10),
#         transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
#         transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
#         transforms.ToTensor(),
#         transforms.RandomErasing(p=0.5, scale=(0.02, 0.2), ratio=(0.3, 3.3)),
#         transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                            std=[0.229, 0.224, 0.225])
#     ])
def get_train_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        # 保持颜色扰动但调整参数
        transforms.ColorJitter(
            brightness=0.15, contrast=0.15, saturation=0.1, hue=0.03
        ),
        transforms.RandomRotation(8),  # 保持旋转但限制角度
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),  # 保留但减少强度
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),  # 保留但调整范围
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])


def get_val_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),  # 调整为224x224
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])