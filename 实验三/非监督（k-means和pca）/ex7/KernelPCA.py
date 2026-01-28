import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.decomposition import KernelPCA

# 设置中文字体支持
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]

# 加载数据集
data = loadmat('./data/ex7faces.mat')
X = data['X'].astype(np.float64) / 255.0  # 归一化像素值到 [0, 1]
print(f"数据集形状: {X.shape}")  # (样本数, 1024)

# 初始化Kernel PCA模型
kpca = KernelPCA(
    n_components=100,
    kernel='rbf',
    gamma=0.01,
    degree=3,
    random_state=42,
    fit_inverse_transform=True  # 添加此参数以支持反向转换
)

# 拟合模型并转换数据
print("正在训练Kernel PCA模型...")
kpca.fit(X)
X_transformed = kpca.transform(X)  # 降维后的数据
X_reconstructed = kpca.inverse_transform(X_transformed)  # 使用主成分重建数据

# 可视化函数
def visualize_faces(data, title, num_samples=100, shape=(32, 32)):
    """可视化人脸图像"""
    fig, axes = plt.subplots(10, 10, figsize=(10, 10))
    fig.suptitle(title, fontsize=16)
    axes = axes.flatten()

    for i in range(min(num_samples, len(data))):
        img = data[i].reshape(shape).T  # 重塑并转置图像
        axes[i].imshow(img, cmap='gray', vmin=0, vmax=1)
        axes[i].axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.96])  # 调整布局，为标题留出空间
    plt.show()


# 可视化原始人脸
visualize_faces(X, "原始人脸图像")


# 可视化重建人脸
visualize_faces(X_reconstructed, "重建人脸图像")

# 可视化原始与重建对比
def visualize_comparison(original, reconstructed, num_samples=10, shape=(32, 32)):
    """可视化原始图像与重建图像的对比"""
    fig, axes = plt.subplots(num_samples, 2, figsize=(8, 2 * num_samples))
    fig.suptitle("原始图像 vs 重建图像", fontsize=16)

    for i in range(num_samples):
        # 原始图像
        axes[i, 0].imshow(original[i].reshape(shape).T, cmap='gray', vmin=0, vmax=1)
        axes[i, 0].set_title("原始")
        axes[i, 0].axis('off')

        # 重建图像
        axes[i, 1].imshow(reconstructed[i].reshape(shape).T, cmap='gray', vmin=0, vmax=1)
        axes[i, 1].set_title("重建")
        axes[i, 1].axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

# 可视化对比
visualize_comparison(X, X_reconstructed)

# 计算重建误差
mse = np.mean((X - X_reconstructed) ** 2)
print(f"重建均方误差: {mse:.6f}")