import os
import warnings
import librosa
import soundfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, learning_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.feature_selection import SelectKBest, f_classif
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning, module="paramiko")
warnings.filterwarnings("ignore", category=UserWarning, module="librosa")

sns.set()
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False



# -------------------------- 音频特征提取（增强维度处理）--------------------------
def extract_feature(file_path, mfcc=True, chroma=True, mel=True):
    try:
        with soundfile.SoundFile(file_path) as sound_file:
            X = sound_file.read(dtype="float32")
            sample_rate = sound_file.samplerate

            # 处理多声道音频（转为单声道）
            if len(X.shape) > 1:
                X = X.mean(axis=1)  # 取平均值转为单声道

            # 声音增强：标准化音频幅度
            X = librosa.util.normalize(X)

            # 静音修剪：去除音频前后的静音部分
            X, _ = librosa.effects.trim(X, top_db=25)

            min_length = 512
            if len(X) < min_length:
                X = np.pad(X, (0, min_length - len(X)), 'constant')

            n_fft = min(2048, len(X))
            hop_length = min(512, len(X) // 4)

            stft = None
            if chroma:
                stft = np.abs(librosa.stft(X, n_fft=n_fft, hop_length=hop_length))

            result = np.array([])

            # 提取MFCC特征（处理空值情况）
            if mfcc:
                mfccs = librosa.feature.mfcc(
                    y=X, sr=sample_rate, n_mfcc=40,
                    n_fft=n_fft, hop_length=hop_length
                )
                if mfccs.size == 0:
                    mfccs = np.zeros((40, 1))  # 生成默认MFCC
                # 计算MFCC的统计特征
                mfccs_mean = np.mean(mfccs, axis=1)
                mfccs_std = np.std(mfccs, axis=1)
                mfccs_max = np.max(mfccs, axis=1)
                mfccs_min = np.min(mfccs, axis=1)
                mfccs_features = np.hstack((mfccs_mean, mfccs_std, mfccs_max, mfccs_min))
                result = np.hstack((result, mfccs_features))

            # 提取色度特征（处理空值情况）
            if chroma:
                if stft is not None and stft.size > 0:
                    chroma = librosa.feature.chroma_stft(
                        S=stft, sr=sample_rate, n_fft=n_fft, hop_length=hop_length
                    )
                else:
                    chroma = np.zeros((12, 1))
                # 计算色度特征的统计特征
                chroma_mean = np.mean(chroma, axis=1)
                chroma_std = np.std(chroma, axis=1)
                chroma_max = np.max(chroma, axis=1)
                chroma_min = np.min(chroma, axis=1)
                chroma_features = np.hstack((chroma_mean, chroma_std, chroma_max, chroma_min))
                result = np.hstack((result, chroma_features))

            # 提取梅尔频谱特征（处理空值情况）
            if mel:
                mel_spec = librosa.feature.melspectrogram(
                    y=X, sr=sample_rate, n_fft=n_fft, hop_length=hop_length
                )
                if mel_spec.size == 0:
                    mel_spec = np.zeros((128, 1))
                # 转换为对数刻度
                mel_spec = librosa.power_to_db(mel_spec)
                # 计算梅尔频谱的统计特征
                mel_mean = np.mean(mel_spec, axis=1)
                mel_std = np.std(mel_spec, axis=1)
                mel_max = np.max(mel_spec, axis=1)
                mel_min = np.min(mel_spec, axis=1)
                mel_features = np.hstack((mel_mean, mel_std, mel_max, mel_min))
                result = np.hstack((result, mel_features))

        return result

    except Exception as e:
        print(f"特征提取错误: {file_path}, 错误: {e}")
        return None


def add_reverb(audio, sample_rate):
    decay = 0.5
    delay = int(0.1 * sample_rate)
    reverb = np.zeros(len(audio) + delay)
    reverb[:len(audio)] = audio
    for i in range(delay, len(reverb)):
        reverb[i] += decay * reverb[i - delay]
    return librosa.util.normalize(reverb[:len(audio)])


def adjust_volume(audio, target_db=-10):
    rms = np.sqrt(np.mean(audio ** 2))
    if rms == 0:
        return audio
    current_db = 20 * np.log10(rms)
    if current_db < target_db:
        gain = target_db - current_db
        scale = 10 ** (gain / 20)
        return audio * scale
    return audio


def augment_audio(audio, sample_rate):
    if np.random.random() < 0.5:     # 50%概率调整音量
        audio = adjust_volume(audio)
    if np.random.random() < 0.3:     # 30%概率添加混响
        audio = add_reverb(audio, sample_rate)
    return audio


def load_audio_dataset(data_dir):
    features, labels = [], []
    for root, _, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.wav'):
                file_path = os.path.join(root, file)
                try:
                    emotion_code = file.split("-")[2]
                    emotion_mapping = {
                        "01": "neutral", "02": "calm", "03": "happy",
                        "04": "sad", "05": "angry", "06": "fearful",
                        "07": "disgust", "08": "surprised"
                    }
                    if emotion_code not in emotion_mapping:
                        continue
                    label = emotion_mapping[emotion_code]
                    feature = extract_feature(file_path)
                    if feature is not None:
                        features.append(feature)
                        labels.append(label)

                    with soundfile.SoundFile(file_path) as sound_file:
                        audio = sound_file.read(dtype="float32")
                        sample_rate = sound_file.samplerate
                        if len(audio.shape) > 1:
                            audio = audio.mean(axis=1)
                        augmented_audio = augment_audio(audio, sample_rate)
                        temp_file = f"temp_aug_{os.path.basename(file)}"
                        soundfile.write(temp_file, augmented_audio, sample_rate)
                        aug_feature = extract_feature(temp_file)
                        os.remove(temp_file)
                        if aug_feature is not None:
                            features.append(aug_feature)
                            labels.append(label)
                except Exception as e:
                    print(f"跳过文件 {file}，错误: {e}")
                    continue
    return np.array(features), np.array(labels)


# ===================== 主程序开始 =====================
print("===== 情绪语音分类任务（XGBoost） =====")
data_dir = r'C:\Users\Jennifer\PycharmProjects\MachineLearning\大作业\audio_speech_actors_01-24'
print(f"正在加载数据: {data_dir}")
X, y = load_audio_dataset(data_dir)

print(f"样本数: {len(X)}")
if len(X) == 0:
    raise ValueError("没有有效样本")

print(f"原始特征维度: {X.shape[1]}")
selector = SelectKBest(score_func=f_classif, k=min(300, X.shape[1]))
X_selected = selector.fit_transform(X, y)
print(f"筛选后特征维度: {X_selected.shape[1]}")

le = LabelEncoder()
y = le.fit_transform(y)
emotion_classes = le.classes_
print(f"情绪标签类别: {emotion_classes}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_selected)

# 定义模型
tree_clf = DecisionTreeClassifier(
    criterion='gini',  # 尝试gini指数
    max_depth=15,  # 增加树深度
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

rf_clf = RandomForestClassifier(
    n_estimators=500,  # 增加树数量
    max_depth=20,  # 加深树深度
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)

xgb_clf = XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='mlogloss',  # 多分类问题使用mlogloss
    random_state=42,
    n_jobs=-1
)

models = {
    'Decision Tree': tree_clf,
    'Random Forest': rf_clf,
    'XGBoost': xgb_clf
}


print("\n交叉验证评估:")
print("{:<20} {:<10} {:<10}".format("Model", "Mean Accuracy", "Std Dev"))
print("-" * 45)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    scores = []
    for train_idx, val_idx in skf.split(X_scaled, y):
        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        scores.append(accuracy_score(y_val, y_pred))
    print(f"{name:<20} {np.mean(scores):<10.4f} {np.std(scores):<10.4f}")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42, stratify=y
)

print("\n最终模型评估结果:")
print("{:<20} {:<10} {:<10} {:<10} {:<10}".format("Model", "Accuracy", "Precision", "Recall", "F1-score"))
print("-" * 60)

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    print(f"{name:<20} {acc:<10.4f} {prec:<10.4f} {rec:<10.4f} {f1:<10.4f}")
    results.append([name, acc, prec, rec, f1])

results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "F1-score"])
plt.figure(figsize=(10, 6))
for metric in ["Accuracy", "Precision", "Recall", "F1-score"]:
    plt.plot(results_df["Model"], results_df[metric], marker='o', label=metric)
plt.title("情绪语音分类模型评估")
plt.xlabel("模型")
plt.ylabel("指标值")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

if hasattr(rf_clf, 'feature_importances_'):
    plt.figure(figsize=(12, 6))
    plt.title("随机森林特征重要性")
    indices = np.argsort(rf_clf.feature_importances_)[-20:]
    plt.barh(range(len(indices)), rf_clf.feature_importances_[indices])
    plt.yticks(range(len(indices)), indices)
    plt.xlabel("重要性")
    plt.tight_layout()
    plt.show()



# 使用pandas绘制模型性能对比图
import pandas as pd

# 确保数据格式正确
if len(results) == 0:
    print("警告：没有结果数据可供可视化")
else:
    # 创建DataFrame用于可视化
    df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "F1-score"])
    df.set_index("Model", inplace=True)

    # 绘制柱状图
    ax = df.plot(kind='bar', figsize=(12, 7), zorder=3)
    plt.title('三种模型性能指标对比')
    plt.ylabel('指标值')
    plt.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)

    # 添加数值标签
    for p in ax.patches:
        height = p.get_height()
        ax.text(p.get_x() + p.get_width() / 2., height + 0.01,
                f'{height:.4f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.show()



# 交叉验证结果箱线图
cv_results = []
for name, model in models.items():
    scores = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, val_idx in skf.split(X_scaled, y):
        X_train_fold, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train_fold, y_val = y[train_idx], y[val_idx]
        model.fit(X_train_fold, y_train_fold)
        y_pred = model.predict(X_val)
        scores.append(accuracy_score(y_val, y_pred))
    cv_results.append(scores)

plt.figure(figsize=(10, 6))
# 修正：保存boxplot的返回值
boxplot = plt.boxplot(cv_results, patch_artist=True)

colors = ['skyblue', 'lightgreen', 'lightcoral']
# 修正：使用boxplot['boxes']访问箱体
for patch, color in zip(boxplot['boxes'], colors):
    patch.set_facecolor(color)

plt.xticks([1, 2, 3], ['决策树', '随机森林', 'XGBoost'])
plt.ylabel('准确率', fontsize=12)
plt.title('三种模型5折交叉验证结果', fontsize=14)
plt.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()



# 混淆矩阵可视化
plt.figure(figsize=(18, 15))
for i, (name, model) in enumerate(models.items()):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    plt.subplot(2, 2, i + 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=emotion_classes, yticklabels=emotion_classes)
    plt.xlabel('预测标签', fontsize=10)
    plt.ylabel('真实标签', fontsize=10)
    plt.title(f'{name}模型混淆矩阵', fontsize=12)

plt.tight_layout()
plt.show()



# 学习曲线可视化
def plot_learning_curve(estimator, title, X, y, ylim=None, cv=5,
                        n_jobs=None, train_sizes=np.linspace(.1, 1.0, 5)):
    plt.figure()
    if ylim is not None:
        plt.ylim(*ylim)
    plt.title(title)
    plt.xlabel("训练样本数")
    plt.ylabel("得分")
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=n_jobs, train_sizes=train_sizes)
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)

    plt.grid()
    plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.1, color="r")
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std, alpha=0.1, color="g")
    plt.plot(train_sizes, train_scores_mean, 'o-', color="r", label="训练集得分")
    plt.plot(train_sizes, test_scores_mean, 'o-', color="g", label="验证集得分")
    plt.legend(loc="best")
    return plt


for name, model in models.items():
    plot_learning_curve(model, f'{name}学习曲线', X_scaled, y, ylim=(0, 1.01), cv=5, n_jobs=-1)

plt.tight_layout()
plt.show()

# 特征重要性对比
importances = []
for name, model in models.items():
    if hasattr(model, 'feature_importances_'):
        model.fit(X_train, y_train)
        importances.append((name, model.feature_importances_))

if len(importances) >= 2:
    n_features = min(20, X_scaled.shape[1])  # 修正：使用X_scaled而非X_selected，假设X_selected未定义
    indices = np.argsort(importances[0][1])[-n_features:]

    plt.figure(figsize=(14, 8))

    for i, (name, imp) in enumerate(importances):
        plt.subplot(1, len(importances), i + 1)
        plt.title(f'{name}特征重要性')
        plt.barh(range(n_features), imp[indices])
        plt.yticks(range(n_features), indices)
        plt.xlabel("重要性")

    plt.tight_layout()
    plt.show()

