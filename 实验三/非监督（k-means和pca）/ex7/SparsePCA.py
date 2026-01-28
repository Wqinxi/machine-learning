import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.decomposition import SparsePCA

# 设置中文字体支持
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]

# 加载数据集
data = loadmat('./data/ex7faces.mat')
X = data['X'].astype(np.float64) / 255.0  # 归一化像素值到 [0, 1]
print(f"数据集形状: {X.shape}")  # (样本数, 1024)

# 初始化Sparse PCA模型
n_components = 100  # 提取的稀疏成分数量
alpha = 0.1  # 稀疏性控制参数 (值越高，成分越稀疏)
ridge_alpha = 0.01  # 重建时的岭回归参数

spca = SparsePCA(
    n_components=n_components,
    alpha=alpha,
    ridge_alpha=ridge_alpha,
    random_state=42,
    verbose=1
)

# 拟合模型并转换数据
print("正在训练Sparse PCA模型...")
spca.fit(X)
X_transformed = spca.transform(X)  # 降维后的数据
X_reconstructed = spca.inverse_transform(X_transformed)  # 使用稀疏成分重建数据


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


def visualize_components(components, title, num_components=36, shape=(32, 32)):
    """可视化主成分"""
    fig, axes = plt.subplots(6, 6, figsize=(8, 8))
    fig.suptitle(title, fontsize=16)
    axes = axes.flatten()

    for i in range(min(num_components, len(components))):
        comp = components[i].reshape(shape).T  # 重塑并转置成分
        vmax = np.max(np.abs(comp))  # 对称色标
        axes[i].imshow(comp, cmap='bwr', vmin=-vmax, vmax=vmax)
        axes[i].axis('off')
        axes[i].set_title(f'成分 {i + 1}')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


# 可视化原始人脸
visualize_faces(X, "原始人脸图像")

# 可视化Sparse PCA成分
visualize_components(spca.components_, "Sparse PCA主成分")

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