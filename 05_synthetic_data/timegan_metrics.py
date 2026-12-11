# 中文说明
# TimeGAN 评估指标
#
# 实现以下论文采用的评估流程：
# Yoon, J., Jarrett, D., & van der Schaar, M. (2019).
# “Time-series Generative Adversarial Networks”（《时间序列生成对抗网络》），NeurIPS 2019。
#
# 也用于评估 GT-GAN；相同指标同样适用于 GRU-ODE 生成器。
#
# 论文第 5.2 节规定：
# 1. 预测得分：事后另训练一个 RNN 来预测下一时间步。
#    - 在合成数据上训练、在真实数据上测试（TSTR，以 MAE 评分）。
#    - MAE 越低，效用越好。
#
# 2. 判别得分：事后另训练一个 RNN 分类器。
#    - 进行真实与合成的二分类。
#    - 准确率越低、两者越难区分，表示保真度越好。
#
# 两种评估模式：
#
# 1. **Yoon 模式**（compute_predictive_score_yoon）：
#    - 对应 TimeGAN 官方仓库的实现。
#    - 以其他特征为输入，只预测最后一个特征。
#    - 使用带 sigmoid 输出的 GRU，要求输入数据已归一化到 [0,1]。
#    - 报告原始 MAE。
#
# 2. **综合模式**（compute_predictive_score）：
#    - 预测全部特征。
#    - 将 TSTR 与 TRTR 基准比较。
#    - 报告 MAE 的比值。
#
# 参考文献：[ref:NCTZ79FF] TimeGAN
"""
TimeGAN Evaluation Metrics

Implements the evaluation protocol from:
Yoon, J., Jarrett, D., & van der Schaar, M. (2019).
"Time-series Generative Adversarial Networks." NeurIPS 2019.

Also used for GT-GAN evaluation (same metrics apply to GRU-ODE generators).

Paper Section 5.2 specifies:
1. Predictive Score: Train post-hoc RNN to predict next step
   - Train on synthetic, test on real (TSTR with MAE)
   - Lower MAE = better utility

2. Discriminative Score: Train post-hoc RNN classifier
   - Binary: distinguish real vs synthetic
   - Lower accuracy = better fidelity (harder to tell apart)

Two evaluation modes:

1. **Yoon Mode** (compute_predictive_score_yoon):
   - Matches official TimeGAN repo
   - Predicts ONLY the last feature using other features as input
   - GRU with sigmoid output (expects [0,1] normalized data)
   - Reports raw MAE

2. **Comprehensive Mode** (compute_predictive_score):
   - Predicts ALL features
   - Compares TSTR vs TRTR baseline
   - Reports MAE ratio

Reference: [ref:NCTZ79FF] TimeGAN
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# 进度条写入 stderr，papermill 会把每次重绘当作一条单独输出。曾经有一次训练在提交的笔记本中留下数千条这类输出。`verbose` 仍控制值得保留的 stdout 提示。若要在交互会话中观察耗时较长的运行，可将此项设为 True。
PROGRESS_BARS = False


class PostHocLSTMPredictor(nn.Module):
    # 中文说明
    # 按 TimeGAN 论文，用 2 层 LSTM 预测下一时间步。
    #
    # 架构（第 5.2 节）：
    # - 输入序列形状为 (batch, seq_len, n_features)。
    # - 2 层 LSTM，每层 hidden_dim 个单元。
    # - 全连接输出层输出 n_features 项。
    # - 根据此前的时间步预测下一步。
    #
    # 用于计算预测得分（以 MAE 衡量的 TSTR）。
    """
    2-layer LSTM for next-step prediction per TimeGAN paper.

    Architecture (Section 5.2):
    - Input: sequences of shape (batch, seq_len, n_features)
    - 2 LSTM layers with hidden_dim units
    - Dense output layer to n_features
    - Predicts next timestep given previous timesteps

    Used for computing predictive score (TSTR with MAE).
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.fc = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 中文说明
        # 前向传播。
        #
        # 参数：
        #     x：输入序列，形状为 (batch, seq_len, n_features)。
        #
        # 返回：
        #     各位置对应的下一步预测，形状为 (batch, seq_len, n_features)。
        """
        Forward pass.

        Args:
            x: Input sequences (batch, seq_len, n_features)

        Returns:
            Predictions for next timestep at each position (batch, seq_len, n_features)
        """
        h, _ = self.lstm(x)
        return self.fc(h)


class PostHocLSTMDiscriminator(nn.Module):
    # 中文说明
    # 按 TimeGAN 论文，用 2 层 LSTM 分类器计算判别得分。
    #
    # 架构（第 5.2 节）：
    # - 输入序列形状为 (batch, seq_len, n_features)。
    # - 2 层 LSTM，每层 hidden_dim 个单元。
    # - 全连接层输出 1 个值，二分类使用 sigmoid。
    # - 将序列分类为真实（1）或合成（0）。
    #
    # 用于计算判别得分，准确率越低表示保真度越好。
    """
    2-layer LSTM classifier for discriminative score per TimeGAN paper.

    Architecture (Section 5.2):
    - Input: sequences of shape (batch, seq_len, n_features)
    - 2 LSTM layers with hidden_dim units
    - Dense output layer to 1 (sigmoid for binary classification)
    - Classifies sequences as real (1) or synthetic (0)

    Used for computing discriminative score (lower accuracy = better fidelity).
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 中文说明
        # 前向传播。
        #
        # 参数：
        #     x：输入序列，形状为 (batch, seq_len, n_features)。
        #
        # 返回：
        #     用于真假分类的原始输出 logits，形状为 (batch, 1)。
        """
        Forward pass.

        Args:
            x: Input sequences (batch, seq_len, n_features)

        Returns:
            Logits for real/fake classification (batch, 1)
        """
        h, _ = self.lstm(x)
        # 使用最后一个隐藏状态进行分类。
        return self.fc(h[:, -1, :])


class GRUPredictor(nn.Module):
    # 中文说明
    # 与 TimeGAN 官方仓库一致的 GRU 预测器。
    #
    # 架构：
    # - 使用 GRU，不使用 LSTM。
    # - hidden_dim = dim // 2。
    # - 采用 sigmoid 输出，要求数据已归一化到 [0, 1]。
    # - 使用其他特征预测最后一个特征。
    """
    GRU predictor matching official TimeGAN repo.

    Architecture:
    - GRU (not LSTM)
    - hidden_dim = dim // 2
    - Sigmoid output (expects [0, 1] normalized data)
    - Predicts last feature using other features
    """

    def __init__(self, input_dim: int, hidden_dim: int | None = None):
        super().__init__()
        # Paper: hidden_dim = int(dim/2) where dim is total features
        if hidden_dim is None:
            hidden_dim = max(input_dim // 2, 4)
        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers=1,  # 论文使用单层。
            batch_first=True,
            bidirectional=False,
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 中文说明
        # 前向传播。
        #
        # 参数：
        #     x：输入序列，形状为 (batch, seq_len, n_features-1)。
        #        调用者已排除最后一个特征。
        #
        # 返回：
        #     经 sigmoid 输出的最后一个特征预测值，形状为 (batch, seq_len, 1)。
        """
        Forward pass.

        Args:
            x: Input sequences (batch, seq_len, n_features-1)
               Note: Last feature already excluded by caller

        Returns:
            Predictions for last feature (batch, seq_len, 1) with sigmoid
        """
        h, _ = self.gru(x)
        return torch.sigmoid(self.fc(h))


class GRUDiscriminator(nn.Module):
    # 中文说明
    # 用于 TimeGAN 评估的 GRU 判别器。
    #
    # 架构：单层 GRU，hidden_dim = input_dim // 2。
    # 报告 |accuracy - 0.5|。0.0 表示无法区分，0.5 表示轻易就能分开。
    """
    GRU discriminator for TimeGAN evaluation.

    Architecture: GRU with hidden_dim = input_dim // 2, single layer.
    Reports |accuracy - 0.5| where 0.0 = indistinguishable, 0.5 = trivially separable.
    """

    def __init__(self, input_dim: int, hidden_dim: int | None = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(input_dim // 2, 4)
        self.hidden_dim = hidden_dim
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)
        return self.fc(h[:, -1, :])


def compute_predictive_score_yoon(
    synthetic: np.ndarray,
    real: np.ndarray,
    iterations: int = 5000,
    batch_size: int = 128,
    device: str | None = None,
    quick_test: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    # 中文说明
    # 按 Yoon 等（2019）的方法计算预测得分。
    #
    # 复现官方仓库中的 metrics/predictive_metrics.py。
    #
    # 方法：
    # - 使用其他特征，只预测最后一个特征。
    # - GRU 配合 sigmoid 输出，要求数据在 [0,1] 内。
    # - 报告原始 MAE，不与基准比较。
    #
    # 参数：
    #     synthetic：合成序列，形状为 (n_samples, seq_len, n_features)。
    #     real：用于评估的真实序列，形状相同。
    #     iterations：训练迭代次数，默认 5000。
    #     batch_size：批量大小，默认 128。
    #     device：'cuda' 或 'cpu'，若为 None 则自动检测。
    #     quick_test：若为 True，减少迭代次数以便测试。
    #     verbose：是否打印进度。
    #
    # 返回：
    #     含 mae、feature_idx、model 的字典。
    """
    Compute predictive score per Yoon et al. (2019).

    Replicates metrics/predictive_metrics.py from official repo.

    Methodology:
    - Predicts ONLY the last feature using other features
    - GRU with sigmoid output (expects [0,1] normalized data)
    - Reports raw MAE (no baseline comparison)

    Args:
        synthetic: Synthetic sequences (n_samples, seq_len, n_features)
        real: Real sequences for evaluation (same shape)
        iterations: Training iterations (default: 5000)
        batch_size: Batch size (default: 128)
        device: 'cuda' or 'cpu' (auto-detected if None)
        quick_test: If True, reduce iterations for testing
        verbose: Print progress

    Returns:
        dict with mae, feature_idx, model
    """
    if quick_test:
        iterations = min(100, iterations)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)
    n_features = synthetic.shape[-1]

    # 检查数据是否看起来已归一化到 [0, 1]。
    data_min, data_max = synthetic.min(), synthetic.max()
    if data_min < -0.1 or data_max > 1.1:
        if verbose:
            # 显示文字：警告：数据范围为 [`{data_min:.2f}`, `{data_max:.2f}`]
            print(f"\nWARNING: Data range [{data_min:.2f}, {data_max:.2f}]")
            # 显示文字：Yoon 指标要求数据已归一化到 [0, 1]。
            print("   Yoon metric expects [0, 1] normalized data.")
            # 显示文字：所得结果可能无法与论文直接比较。
            print("   Results may not be comparable to paper.\n")

    if verbose:
        # 显示文字：预测得分（Yoon 等）
        print("Predictive Score (Yoon et al.)")
        # 显示文字：特征：`{n_features - 1}` 个输入 → 1 个输出（最后一个特征）
        print(f"  Features: {n_features - 1} input → 1 output (last feature)")
        # 显示文字：迭代次数：`{iterations}`；批量大小：`{batch_size}`
        print(f"  Iterations: {iterations}, Batch size: {batch_size}")

    hidden_dim = max(n_features // 2, 4)
    model = GRUPredictor(n_features - 1, hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters())
    criterion = nn.L1Loss()  # 平均绝对误差（MAE）损失。

    # 从合成数据准备训练样本。X 使用除最后一步以外的时间步、除最后一个以外的所有特征。Y 只保留最后一个特征，并错开 1 步，以预测下一步。
    def prepare_paper_data(data: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        # 中文说明
        # 按论文方法准备 X 与 Y。
        """Prepare X and Y per paper's methodology."""
        # X：[:-1, :(dim-1)]，去掉最后一个时间步和最后一个特征。
        X = torch.tensor(data[:, :-1, :-1], dtype=torch.float32)
        # Y：[1:, (dim-1)]，时间错开 1 步，只保留最后一个特征。
        Y = torch.tensor(data[:, 1:, -1:], dtype=torch.float32)
        return X, Y

    X_train, Y_train = prepare_paper_data(synthetic)
    n_train = len(X_train)

    # 训练循环按迭代次数计数，不按完整遍历数据的轮数计数。
    model.train()
    iterator = tqdm(range(iterations), desc="Yoon Predictive", disable=not PROGRESS_BARS)
    for _ in iterator:
        # 随机抽取小批量，遵循论文做法。
        idx = np.random.permutation(n_train)[:batch_size]
        X_batch = X_train[idx].to(device)
        Y_batch = Y_train[idx].to(device)

        optimizer.zero_grad()
        Y_pred = model(X_batch)
        loss = criterion(Y_pred, Y_batch)
        loss.backward()
        optimizer.step()

        if verbose:
            iterator.set_postfix(loss=loss.item())

    # 在真实数据上评估。
    model.eval()
    X_real, Y_real = prepare_paper_data(real)
    X_real = X_real.to(device)
    Y_real = Y_real.to(device)

    with torch.no_grad():
        Y_pred = model(X_real)
        mae = torch.abs(Y_pred - Y_real).mean().item()

    if verbose:
        print("\nPredictive Score (Yoon et al.):")
        # 显示文字：真实数据上的 MAE：`{mae:.6f}`
        print(f"  MAE on real data: {mae:.6f}")
        # 显示文字：（论文报告 GOOG 股票的结果约为 0.04）
        print("  (Paper reports ~0.04 for GOOG stock)")

    return {
        "mae": mae,
        "feature_idx": n_features - 1,
        "model": model,
    }


def compute_discriminative_score_yoon(
    real: np.ndarray,
    synthetic: np.ndarray,
    iterations: int = 2000,
    batch_size: int = 128,
    device: str | None = None,
    quick_test: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    # 中文说明
    # 按 Yoon 等（2019）的方法计算判别得分。
    #
    # 指标为 |accuracy - 0.5|。0.0 表示不可区分，0.5 表示很容易分开。
    # 数据应先用最小－最大归一化缩放至 [0, 1]。
    #
    # 参数：
    #     real：真实序列，形状为 (n_samples, seq_len, n_features)。
    #     synthetic：合成序列，形状相同。
    #     iterations：训练迭代次数，默认 2000。
    #     batch_size：批量大小，默认 128。
    #     device：'cuda' 或 'cpu'，若为 None 则自动检测。
    #     quick_test：若为 True，则减少迭代次数以便测试。
    #     verbose：是否输出进度。
    #
    # 返回：
    #     含 score、accuracy、model 的字典。
    """
    Compute discriminative score per Yoon et al. (2019).

    Metric: |accuracy - 0.5| where 0.0 = indistinguishable, 0.5 = trivially separable.
    Data should be MinMax normalized to [0, 1].

    Args:
        real: Real sequences (n_samples, seq_len, n_features)
        synthetic: Synthetic sequences (same shape)
        iterations: Training iterations (default: 2000)
        batch_size: Batch size (default: 128)
        device: 'cuda' or 'cpu' (auto-detected if None)
        quick_test: If True, reduce iterations for testing
        verbose: Print progress

    Returns:
        dict with score, accuracy, model
    """
    if quick_test:
        iterations = min(100, iterations)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)
    n_features = real.shape[-1]

    # 数据未归一化时给出提示。
    data_min, data_max = real.min(), real.max()
    if (data_min < -0.1 or data_max > 1.1) and verbose:
        # 显示文字：警告：数据范围为 [`{data_min:.2f}`, `{data_max:.2f}`]，期望为 [0, 1]
        print(f"WARNING: Data range [{data_min:.2f}, {data_max:.2f}] - expected [0, 1]")

    hidden_dim = max(n_features // 2, 4)
    model = GRUDiscriminator(n_features, hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters())
    criterion = nn.BCEWithLogitsLoss()

    # 平衡样本数量并合并两组数据。
    n_samples = min(len(real), len(synthetic))
    X = np.concatenate([real[:n_samples], synthetic[:n_samples]], axis=0)
    y = np.array([1] * n_samples + [0] * n_samples)

    # 打乱顺序后按 70/30 划分。
    indices = np.random.permutation(len(X))
    X, y = X[indices], y[indices]
    n_train = int(0.7 * len(X))
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    # 按迭代次数训练。
    model.train()
    iterator = tqdm(range(iterations), desc="Discriminator", disable=not PROGRESS_BARS)
    for _ in iterator:
        idx = np.random.permutation(len(X_train_t))[:batch_size]
        X_batch = X_train_t[idx].to(device)
        y_batch = y_train_t[idx].to(device)

        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()

    # 评估。
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X_test_t.to(device))).cpu().numpy().flatten()
        preds = (probs > 0.5).astype(int)

    accuracy = accuracy_score(y_test, preds)
    score = abs(accuracy - 0.5)

    if verbose:
        # 显示文字：判别结果：准确率=`{accuracy:.1%}`，得分=`{score:.4f}`
        print(f"Discriminative: accuracy={accuracy:.1%}, score={score:.4f}")

    return {"score": score, "accuracy": accuracy, "model": model}


def compute_predictive_score(
    synthetic: np.ndarray,
    real_holdout: np.ndarray,
    hidden_dim: int = 128,
    num_layers: int = 2,
    epochs: int = 100,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    device: str | None = None,
    quick_test: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    # 中文说明
    # 按 TimeGAN 论文第 5.2 节计算预测得分。
    #
    # 流程：
    # 1. 在合成数据上训练 LSTM 预测器，预测下一时间步。
    # 2. 在留出的真实数据上以 MAE 评估。
    # 3. 与 TRTR 基准比较，即用真实数据训练、在真实数据上测试。
    #
    # 比值 TSTR_MAE / TRTR_MAE 表示效用：
    # - 若接近 1.0，合成数据保留了可用于预测的模式。
    # - 若远大于 1.0，合成数据丢失了时间结构。
    #
    # 重要：评估前按特征分别标准化，以免成交量等高方差特征主导 MAE。
    #
    # 参数：
    #     synthetic：合成序列，形状为 (n_samples, seq_len, n_features)。
    #     real_holdout：留出的真实序列，生成器从未见过。
    #     hidden_dim：LSTM 隐藏维数，论文中为 128。
    #     num_layers：LSTM 层数，论文中为 2。
    #     epochs：训练轮数。
    #     batch_size：批量大小。
    #     learning_rate：学习率。
    #     device：'cuda' 或 'cpu'，若为 None 则自动检测。
    #     quick_test：若为 True，减少轮数以加快测试。
    #     verbose：是否输出进度。
    #
    # 返回：
    #     字典包含：
    #     - mae_tstr：合成训练、真实测试的 MAE，按标准化尺度计算。
    #     - mae_trtr：真实训练、真实测试的基准 MAE，按相同尺度计算。
    #     - ratio：mae_tstr / mae_trtr，越低越好，1.0 表示与基准完全一致。
    #     - model_tstr：训练好的 TSTR 模型。
    #     - model_trtr：训练好的 TRTR 模型。
    """
    Compute predictive score per TimeGAN paper (Section 5.2).

    Protocol:
    1. Train LSTM predictor on SYNTHETIC data to predict next timestep
    2. Evaluate on REAL holdout data using MAE
    3. Compare to TRTR baseline (train on real, test on real)

    The ratio TSTR_MAE / TRTR_MAE indicates utility:
    - Ratio ~1.0: Synthetic data preserves predictive patterns
    - Ratio >> 1.0: Synthetic data lost temporal structure

    IMPORTANT: Data is normalized per-feature before evaluation to prevent
    high-variance features (e.g., volume) from dominating the MAE calculation.

    Args:
        synthetic: Synthetic sequences (n_samples, seq_len, n_features)
        real_holdout: Real holdout sequences (never seen by generator)
        hidden_dim: LSTM hidden dimension (paper: 128)
        num_layers: Number of LSTM layers (paper: 2)
        epochs: Training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        device: 'cuda' or 'cpu' (auto-detected if None)
        quick_test: If True, reduce epochs for faster testing
        verbose: Print progress

    Returns:
        dict with:
        - mae_tstr: MAE when trained on synthetic, tested on real (normalized)
        - mae_trtr: MAE when trained on real, tested on real (baseline, normalized)
        - ratio: mae_tstr / mae_trtr (lower is better, 1.0 = perfect)
        - model_tstr: Trained TSTR model
        - model_trtr: Trained TRTR model
    """
    if quick_test:
        epochs = min(10, epochs)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)
    n_features = synthetic.shape[-1]

    # 按特征分别标准化，以使它们对 MAE 有相当的贡献；从评估目标，也就是留出的真实数据，估计均值和标准差。
    holdout_flat = real_holdout.reshape(-1, n_features)
    feat_mean = holdout_flat.mean(axis=0, keepdims=True)
    feat_std = holdout_flat.std(axis=0, keepdims=True) + 1e-8

    if verbose:
        # 显示文字：正在标准化数据，以进行公平比较……
        print("\nNormalizing data for fair evaluation...")
        # 显示文字：特征均值：`{feat_mean.flatten()[:3]}`……（展示前 3 项）
        print(f"  Feature means: {feat_mean.flatten()[:3]}... (showing first 3)")
        # 显示文字：特征标准差：`{feat_std.flatten()[:3]}`……（展示前 3 项）
        print(f"  Feature stds:  {feat_std.flatten()[:3]}... (showing first 3)")

    # 使用留出集的统计量标准化所有数据。
    synthetic_norm = (synthetic - feat_mean) / feat_std
    real_holdout_norm = (real_holdout - feat_mean) / feat_std

    # 把留出的真实数据划成训练部分（供 TRTR 使用）与测试部分。
    n_holdout = len(real_holdout_norm)
    n_train_real = int(0.7 * n_holdout)
    real_train = real_holdout_norm[:n_train_real]
    real_test = real_holdout_norm[n_train_real:]

    def prepare_prediction_data(sequences: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        # 中文说明
        # 准备 X（除最后一步外的所有时间步）与 Y（错开 1 步）。
        """Prepare X (all but last timestep) and Y (shifted by 1)."""
        X = torch.tensor(sequences[:, :-1, :], dtype=torch.float32)
        Y = torch.tensor(sequences[:, 1:, :], dtype=torch.float32)
        return X, Y

    def train_predictor(
        train_data: np.ndarray,
        n_epochs: int,
        desc: str,
    ) -> PostHocLSTMPredictor:
        # 中文说明
        # 在指定数据上训练 LSTM 预测器。
        """Train LSTM predictor on given data."""
        model = PostHocLSTMPredictor(n_features, hidden_dim, num_layers).to(device)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.L1Loss()  # 平均绝对误差（MAE）损失。

        X_train, Y_train = prepare_prediction_data(train_data)
        dataset = TensorDataset(X_train, Y_train)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        model.train()
        iterator = tqdm(range(n_epochs), desc=desc, disable=not PROGRESS_BARS)
        for _ in iterator:
            epoch_loss = 0.0
            for X_batch, Y_batch in loader:
                X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)

                optimizer.zero_grad()
                Y_pred = model(X_batch)
                loss = criterion(Y_pred, Y_batch)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            if verbose:
                iterator.set_postfix(loss=epoch_loss / len(loader))

        return model

    def evaluate_predictor(model: PostHocLSTMPredictor, test_data: np.ndarray) -> float:
        # 中文说明
        # 在测试数据上评估 MAE。
        """Evaluate MAE on test data."""
        model.eval()
        X_test, Y_test = prepare_prediction_data(test_data)
        X_test, Y_test = X_test.to(device), Y_test.to(device)

        with torch.no_grad():
            Y_pred = model(X_test)
            mae = torch.abs(Y_pred - Y_test).mean().item()

        return mae

    # TSTR：在标准化后的合成数据上训练，在标准化后的真实数据上测试。
    model_tstr = train_predictor(synthetic_norm, epochs, "TSTR Predictor")
    mae_tstr = evaluate_predictor(model_tstr, real_test)

    # TRTR：用真实数据训练，在真实数据上测试，作为基准。
    model_trtr = train_predictor(real_train, epochs, "TRTR Predictor")
    mae_trtr = evaluate_predictor(model_trtr, real_test)

    # 计算比值。
    ratio = mae_tstr / mae_trtr if mae_trtr > 0 else float("inf")

    if verbose:
        # 显示文字：预测得分（MAE 越低越好）：
        print("\nPredictive Score (MAE, lower is better):")
        # 显示文字：TRTR（基准）：`{mae_trtr:.6f}`
        print(f"  TRTR (baseline): {mae_trtr:.6f}")
        # 显示文字：TSTR（合成数据）：`{mae_tstr:.6f}`
        print(f"  TSTR (synthetic): {mae_tstr:.6f}")
        # 显示文字：比值（TSTR/TRTR）：`{ratio:.3f}`
        print(f"  Ratio (TSTR/TRTR): {ratio:.3f}")
        if ratio <= 1.1:
            # 显示文字：评估：[通过] 效用良好
            print("  Assessment: [OK] Good utility")
        elif ratio <= 1.5:
            # 显示文字：评估：[注意] 效用中等
            print("  Assessment: WARNING: Moderate utility")
        else:
            # 显示文字：评估：[未通过] 效用较差
            print("  Assessment: [FAIL] Poor utility")

    return {
        "mae_tstr": mae_tstr,
        "mae_trtr": mae_trtr,
        "ratio": ratio,
        "model_tstr": model_tstr,
        "model_trtr": model_trtr,
    }


def compute_discriminative_score(
    real: np.ndarray,
    synthetic: np.ndarray,
    hidden_dim: int = 128,
    num_layers: int = 2,
    epochs: int = 50,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    device: str | None = None,
    quick_test: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    # 中文说明
    # 按 TimeGAN 论文第 5.2 节计算判别得分。
    #
    # 流程：
    # 1. 训练 LSTM 分类器区分真实与合成序列。
    # 2. 在留出的测试集上评估准确率。
    # 3. 准确率越低，两者越难区分，保真度越好。
    #
    # 目标：准确率约为 50%，表示无法区分。
    # 良好：准确率 < 70%。
    # 较差：准确率 > 85%。
    #
    # 参数：
    #     real：真实序列，形状为 (n_samples, seq_len, n_features)。
    #     synthetic：合成序列，形状相同。
    #     hidden_dim：LSTM 隐藏维数，论文中为 128。
    #     num_layers：LSTM 层数，论文中为 2。
    #     epochs：训练轮数。
    #     batch_size：批量大小。
    #     learning_rate：学习率。
    #     device：'cuda' 或 'cpu'，若为 None 则自动检测。
    #     quick_test：若为 True，减少轮数以加快测试。
    #     verbose：是否输出进度。
    #
    # 返回：
    #     字典包含：
    #     - accuracy：分类准确率，越低表示保真度越好。
    #     - auc：ROC AUC 得分。
    #     - model：训练后的判别器。
    """
    Compute discriminative score per TimeGAN paper (Section 5.2).

    Protocol:
    1. Train LSTM classifier to distinguish real vs synthetic
    2. Evaluate accuracy on held-out test set
    3. Lower accuracy = better fidelity (harder to tell apart)

    Target: Accuracy ~50% = indistinguishable
    Good: Accuracy < 70%
    Poor: Accuracy > 85%

    Args:
        real: Real sequences (n_samples, seq_len, n_features)
        synthetic: Synthetic sequences (same shape)
        hidden_dim: LSTM hidden dimension (paper: 128)
        num_layers: Number of LSTM layers (paper: 2)
        epochs: Training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        device: 'cuda' or 'cpu' (auto-detected if None)
        quick_test: If True, reduce epochs for faster testing
        verbose: Print progress

    Returns:
        dict with:
        - accuracy: Classification accuracy (lower = better fidelity)
        - auc: ROC AUC score
        - model: Trained discriminator
    """
    if quick_test:
        epochs = min(10, epochs)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)
    n_features = real.shape[-1]

    # 按特征标准化数据，使用真实数据的统计量。
    real_flat = real.reshape(-1, n_features)
    feat_mean = real_flat.mean(axis=0, keepdims=True)
    feat_std = real_flat.std(axis=0, keepdims=True) + 1e-8

    real_norm = (real - feat_mean) / feat_std
    synth_norm = (synthetic - feat_mean) / feat_std

    # 平衡两个数据集的大小。
    n_samples = min(len(real_norm), len(synth_norm))
    real_subset = real_norm[:n_samples]
    synth_subset = synth_norm[:n_samples]

    # 固定按顺序切分 80/20，与基准评估方法一致。这可使真实和合成两个测试集都取各自时间上最新的数据。
    n_train = int(0.8 * n_samples)
    train_idx = np.arange(n_train)
    test_idx = np.arange(n_train, n_samples)

    # 分别为训练和测试拼接真实与合成数据。
    X_train = np.concatenate([real_subset[train_idx], synth_subset[train_idx]], axis=0)
    X_test = np.concatenate([real_subset[test_idx], synth_subset[test_idx]], axis=0)

    n_train_samples = len(train_idx)
    n_test_samples = len(test_idx)
    y_train = np.concatenate([np.ones(n_train_samples), np.zeros(n_train_samples)])
    y_test = np.concatenate([np.ones(n_test_samples), np.zeros(n_test_samples)])

    # 转换为张量。
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

    # 创建数据加载器。
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 初始化模型。
    model = PostHocLSTMDiscriminator(n_features, hidden_dim, num_layers).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()

    # 训练循环。
    model.train()
    iterator = tqdm(range(epochs), desc="Discriminator", disable=not PROGRESS_BARS)
    for _ in iterator:
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        if verbose:
            iterator.set_postfix(loss=epoch_loss / len(train_loader))

    # 评估。
    model.eval()
    X_test_t = X_test_t.to(device)

    with torch.no_grad():
        logits = model(X_test_t)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()
        preds = (probs > 0.5).astype(int)

    accuracy = accuracy_score(y_test, preds)
    try:
        auc = roc_auc_score(y_test, probs)
    except ValueError:
        auc = 0.5

    if verbose:
        # 显示文字：判别得分（准确率越低越好）：
        print("\nDiscriminative Score (lower accuracy = better):")
        # 显示文字：准确率：`{accuracy:.1%}`
        print(f"  Accuracy: {accuracy:.1%}")
        print(f"  ROC AUC: {auc:.4f}")
        if accuracy <= 0.55:
            # 显示文字：评估：[通过] 保真度优异，两组不可区分
            print("  Assessment: [OK] Excellent fidelity (indistinguishable)")
        elif accuracy <= 0.70:
            # 显示文字：评估：[通过] 保真度良好
            print("  Assessment: [OK] Good fidelity")
        elif accuracy <= 0.85:
            # 显示文字：评估：[注意] 保真度中等
            print("  Assessment: WARNING: Moderate fidelity")
        else:
            # 显示文字：评估：[未通过] 保真度较差，很容易区分
            print("  Assessment: [FAIL] Poor fidelity (easily distinguished)")

    return {
        "accuracy": accuracy,
        "auc": auc,
        "model": model,
    }


def run_timegan_evaluation(
    synthetic: np.ndarray,
    real_train: np.ndarray,
    real_holdout: np.ndarray,
    hidden_dim: int = 128,
    num_layers: int = 2,
    epochs_pred: int = 100,
    epochs_disc: int = 50,
    iterations_yoon: int = 5000,
    device: str | None = None,
    quick_test: bool = False,
    verbose: bool = True,
    include_yoon: bool = True,
) -> dict[str, Any]:
    # 中文说明
    # 运行完整的 TimeGAN 评估套件。
    #
    # 包括：
    # 1. 可选的 Yoon 预测得分：预测最后一个特征。
    # 2. 综合预测得分：对全部特征做 TSTR，并与基准比较。
    # 3. 判别得分。
    #
    # 参数：
    #     synthetic：生成器产生的合成序列。
    #     real_train：用于判别训练的真实序列。
    #     real_holdout：用于预测评估的留出真实序列。
    #     hidden_dim：LSTM 隐藏维数。
    #     num_layers：LSTM 层数。
    #     epochs_pred：综合预测模型的训练轮数。
    #     epochs_disc：判别器训练轮数。
    #     iterations_yoon：Yoon 指标的迭代次数，默认 5000。
    #     device：计算设备。
    #     quick_test：减少轮数或迭代次数以便测试。
    #     verbose：是否打印结果。
    #     include_yoon：若为 True，运行 Yoon 指标以供比较。
    #
    # 返回：
    #     含 yoon、predictive、discriminative、summary 的字典。
    """
    Run complete TimeGAN evaluation suite.

    Combines:
    1. Yoon predictive score (optional): Last-feature prediction
    2. Comprehensive predictive score: All-feature TSTR with baseline
    3. Discriminative score

    Args:
        synthetic: Synthetic sequences from generator
        real_train: Real sequences for discriminative training
        real_holdout: Real sequences for predictive evaluation
        hidden_dim: LSTM hidden dimension
        num_layers: Number of LSTM layers
        epochs_pred: Epochs for comprehensive predictive model
        epochs_disc: Epochs for discriminator
        iterations_yoon: Iterations for Yoon metric (default: 5000)
        device: Compute device
        quick_test: Reduce epochs/iterations for testing
        verbose: Print results
        include_yoon: If True, run Yoon metric for comparison

    Returns:
        dict with yoon, predictive, discriminative, summary
    """
    if verbose:
        print("=" * 60)
        # 显示文字：TimeGAN 评估套件
        print("TimeGAN Evaluation Suite")
        print("=" * 60)
        # 显示文字：参考：Yoon 等，NeurIPS 2019，第 5.2 节
        print("\nReference: Yoon et al., NeurIPS 2019, Section 5.2")

    # 对齐数据形状。
    min_samples = min(len(synthetic), len(real_train), len(real_holdout))
    min_seq_len = min(synthetic.shape[1], real_train.shape[1], real_holdout.shape[1])
    min_features = min(synthetic.shape[2], real_train.shape[2], real_holdout.shape[2])

    synthetic = synthetic[:min_samples, :min_seq_len, :min_features]
    real_train = real_train[:min_samples, :min_seq_len, :min_features]
    real_holdout = real_holdout[:min_samples, :min_seq_len, :min_features]

    results = {}

    # 1. Yoon 预测得分（可选）。
    if include_yoon:
        if verbose:
            print("\n1. YOON PREDICTIVE SCORE")
            print("-" * 40)
            # 显示文字：（按 Yoon 等的方法预测最后一个特征）
            print("(Last-feature prediction per Yoon et al.)")
        yoon_results = compute_predictive_score_yoon(
            synthetic=synthetic,
            real=real_holdout,
            iterations=iterations_yoon,
            device=device,
            quick_test=quick_test,
            verbose=verbose,
        )
        results["yoon"] = yoon_results

    # 2. 综合预测得分。
    if verbose:
        section_num = "2" if include_yoon else "1"
        # 显示文字：`{section_num}`. 综合预测得分（效用）
        print(f"\n{section_num}. COMPREHENSIVE PREDICTIVE SCORE (Utility)")
        print("-" * 40)
        # 显示文字：（所有特征均做 TSTR，以 TRTR 为基准）
        print("(All-feature TSTR with TRTR baseline)")
    pred_results = compute_predictive_score(
        synthetic=synthetic,
        real_holdout=real_holdout,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        epochs=epochs_pred,
        device=device,
        quick_test=quick_test,
        verbose=verbose,
    )
    results["predictive"] = pred_results

    # 3. 判别得分。
    if verbose:
        section_num = "3" if include_yoon else "2"
        # 显示文字：`{section_num}`. 判别得分（保真度）
        print(f"\n{section_num}. DISCRIMINATIVE SCORE (Fidelity)")
        print("-" * 40)
    disc_results = compute_discriminative_score(
        real=real_train,
        synthetic=synthetic,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        epochs=epochs_disc,
        device=device,
        quick_test=quick_test,
        verbose=verbose,
    )
    results["discriminative"] = disc_results

    # 汇总各项结果。
    if verbose:
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)

        if include_yoon:
            # 显示文字：Yoon 指标（最后一个特征预测）：
            print("\nYoon Metric (last-feature prediction):")
            # 显示文字：最后一个特征的 MAE：`{yoon_results['mae']:.6f}`
            print(f"  MAE on last feature: {yoon_results['mae']:.6f}")
            print("  (Paper reports ~0.04 for GOOG stock)")

        # 显示文字：综合评估：
        print("\nComprehensive Assessment:")
        # 显示文字：预测得分（MAE 比值）：`{pred_results['ratio']:.3f}`
        print(f"  Predictive Score (MAE ratio): {pred_results['ratio']:.3f}")
        # 显示文字：判别得分（准确率）：`{disc_results['accuracy']:.1%}`
        print(f"  Discriminative Score (accuracy): {disc_results['accuracy']:.1%}")

        # 总体评估。
        pred_good = pred_results["ratio"] <= 1.2
        disc_good = disc_results["accuracy"] <= 0.70

        if pred_good and disc_good:
            # 显示文字：总体：[通过] 生成器通过两项检验
            print("\n  Overall: [OK] Generator passes both tests")
        elif pred_good or disc_good:
            # 显示文字：总体：[注意] 生成器通过一项检验
            print("\n  Overall: WARNING: Generator passes one test")
        else:
            # 显示文字：总体：[未通过] 生成器两项检验都未通过
            print("\n  Overall: [FAIL] Generator fails both tests")

    # 构建汇总结果。
    summary = {
        "mae_ratio": pred_results["ratio"],
        "disc_accuracy": disc_results["accuracy"],
        "disc_auc": disc_results["auc"],
    }
    if include_yoon:
        summary["yoon_mae"] = yoon_results["mae"]

    results["summary"] = summary
    return results


if __name__ == "__main__":
    # 用随机数据快速测试。
    # 显示文字：TimeGAN 指标模块：快速测试
    print("TimeGAN Metrics Module - Quick Test")
    print("=" * 40)

    # 生成随机测试数据。
    np.random.seed(42)
    n_samples = 100
    seq_len = 24
    n_features = 6

    real_train = np.random.randn(n_samples, seq_len, n_features).astype(np.float32)
    real_holdout = np.random.randn(n_samples, seq_len, n_features).astype(np.float32)
    synthetic = np.random.randn(n_samples, seq_len, n_features).astype(np.float32)

    # 运行快速评估。
    results = run_timegan_evaluation(
        synthetic=synthetic,
        real_train=real_train,
        real_holdout=real_holdout,
        quick_test=True,
        verbose=True,
    )

    # 显示文字：测试成功完成！
    print("\nTest completed successfully!")
