# 中文说明
# 监督式自编码器（Jane Street 架构）。
#
# 具有三个输出头的网络：
# 1. 解码器：重构输入特征（起正则化作用）
# 2. 辅助预测头：根据瓶颈层表示进行预测（迫使模型学到具有预测能力的嵌入表示）
# 3. 主预测头：采用带跳跃连接的完整多层感知机（预测效果最佳）
#
# 网络采用 BatchNorm、Swish 激活函数、GaussianNoise 和跳跃连接。
# 同时支持分类输出（sigmoid）和回归输出（linear）。
"""Supervised Autoencoder (Jane Street architecture).

Three-headed network:
1. Decoder: reconstructs input features (regularization)
2. Aux Head: predicts from bottleneck (forces predictive embedding)
3. Main Head: full MLP with skip connection (best predictions)

Features: BatchNorm, Swish activation, GaussianNoise, skip connections.
Supports both classification (sigmoid) and regression (linear) output.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Swish(nn.Module):
    # 中文说明
    # Swish 激活函数：x * sigmoid(x)。
    #
    # 也称为 SiLU。为便于教学，这里显式实现了该函数。
    # 相较于 ReLU，Swish 的优势在于函数平滑、非单调，具有自门控特性，且不会产生失活神经元。
    """Swish activation: x * sigmoid(x).

    Also known as SiLU. Implemented explicitly for pedagogical clarity.
    Better than ReLU: smooth, non-monotonic, self-gated, no dead neurons.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class GaussianNoise(nn.Module):
    # 中文说明
    # 训练时使用的加性高斯噪声（可替代 dropout）。
    #
    # dropout 以乘法方式施加噪声，这里则直接加上连续噪声。
    # 对于连续特征，如果希望引入不确定性又不将特征值置零，这种方式更合适。
    #
    # 参数：
    #     std: 所加噪声的标准差
    """Additive Gaussian noise during training (dropout alternative).

    Unlike dropout (multiplicative), this adds continuous noise.
    Better for continuous features where we want uncertainty, not zeroing.

    Args:
        std: Standard deviation of noise to add
    """

    def __init__(self, std: float = 0.1):
        super().__init__()
        self.std = std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            noise = torch.randn_like(x) * self.std
            return x + noise
        return x


class SupervisedAutoencoder(nn.Module):
    # 中文说明
    # Jane Street 监督式自编码器多层感知机。
    #
    # 具有三个输出头的架构：
    # 1. 解码器：重构输入特征（起正则化作用）
    # 2. 辅助预测头：根据瓶颈层表示进行预测（迫使模型学到具有预测能力的嵌入表示）
    # 3. 主预测头：采用带跳跃连接的完整多层感知机（预测效果最佳）
    #
    # 参数：
    #     n_features: 输入特征数
    #     n_labels: 输出标签数
    #     hidden_units: 各隐藏层的大小 [encoder, decoder_mlp, mlp1, mlp2, ...]
    #     dropout_rates: 各位置的 dropout 比率
    #     noise_std: 输入噪声的标准差
    #     output_activation: 分类使用 "sigmoid"，回归使用 "linear"
    """Jane Street Supervised Autoencoder MLP.

    Three-headed architecture:
    1. Decoder: reconstructs input features (regularization)
    2. Aux Head: predicts from bottleneck (forces predictive embedding)
    3. Main Head: full MLP with skip connection (best predictions)

    Args:
        n_features: Number of input features
        n_labels: Number of output labels
        hidden_units: Hidden layer sizes [encoder, decoder_mlp, mlp1, mlp2, ...]
        dropout_rates: Dropout rates for each position
        noise_std: Standard deviation for input noise
        output_activation: "sigmoid" for classification, "linear" for regression
    """

    # Keras 的 `BatchNormalization()` 默认使用 eps=1e-3，
    # 更新运行统计量时默认使用 momentum=0.99。PyTorch 的约定恰好相反：
    # `momentum` 表示新批次的权重，因此与 Keras 默认值等效的取值为 1 - 0.99 = 0.01。
    # 使用 PyTorch 的默认值（eps=1e-5, momentum=0.1）会使评估时使用的统计量
    # 严重偏向每轮训练中最后一个横截面的数据，
    # 从而在金融面板数据上产生随时间变化的漂移。
    BN_EPS = 1e-3
    BN_MOMENTUM = 0.01

    def __init__(
        self,
        n_features: int,
        n_labels: int = 1,
        hidden_units: list[int] | None = None,
        dropout_rates: list[float] | None = None,
        noise_std: float = 0.035,
        output_activation: str = "sigmoid",
    ):
        super().__init__()

        if hidden_units is None:
            hidden_units = [96, 96, 896, 448, 448, 256]
        if dropout_rates is None:
            dropout_rates = [0.035, 0.038, 0.424, 0.104, 0.492, 0.320, 0.272, 0.438]

        if len(hidden_units) != 6:
            raise ValueError(
                f"hidden_units must contain exactly 6 entries (encoder, aux_hidden, "
                f"main_mlp_1..4); got {len(hidden_units)}"
            )
        if len(dropout_rates) != 8:
            raise ValueError(
                f"dropout_rates must contain exactly 8 entries (noise, decoder, aux, "
                f"main_input, main_1..4); got {len(dropout_rates)}"
            )
        if output_activation not in {"sigmoid", "linear", "identity"}:
            raise ValueError(
                f"output_activation must be 'sigmoid' / 'linear' / 'identity'; "
                f"got {output_activation!r}"
            )

        self.n_features = n_features
        self.n_labels = n_labels
        self.output_activation = output_activation

        bn_eps = self.BN_EPS
        bn_mom = self.BN_MOMENTUM

        # 编码器：输入 -> 瓶颈层
        self.input_bn = nn.BatchNorm1d(n_features, eps=bn_eps, momentum=bn_mom)
        self.input_noise = GaussianNoise(noise_std)
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden_units[0]),
            nn.BatchNorm1d(hidden_units[0], eps=bn_eps, momentum=bn_mom),
            Swish(),
        )

        # 解码器：根据瓶颈层表示重构输入
        self.decoder_dropout = nn.Dropout(dropout_rates[1])
        self.decoder = nn.Linear(hidden_units[0], n_features)

        # 辅助预测头：根据解码器的输出进行预测
        def _make_output_act() -> nn.Module:
            return nn.Sigmoid() if output_activation == "sigmoid" else nn.Identity()

        self.aux_head = nn.Sequential(
            nn.Linear(n_features, hidden_units[1]),
            nn.BatchNorm1d(hidden_units[1], eps=bn_eps, momentum=bn_mom),
            Swish(),
            nn.Dropout(dropout_rates[2]),
            nn.Linear(hidden_units[1], n_labels),
            _make_output_act(),
        )

        # 带跳跃连接的 MLP 主预测头
        concat_dim = n_features + hidden_units[0]
        self.main_bn = nn.BatchNorm1d(concat_dim, eps=bn_eps, momentum=bn_mom)
        self.main_dropout_input = nn.Dropout(dropout_rates[3])

        mlp_layers: list[nn.Module] = []
        in_dim = concat_dim
        for i, out_dim in enumerate(hidden_units[2:]):
            mlp_layers.extend(
                [
                    nn.Linear(in_dim, out_dim),
                    nn.BatchNorm1d(out_dim, eps=bn_eps, momentum=bn_mom),
                    Swish(),
                    nn.Dropout(dropout_rates[min(i + 4, len(dropout_rates) - 1)]),
                ]
            )
            in_dim = out_dim

        self.main_mlp = nn.Sequential(*mlp_layers)
        self.main_output = nn.Sequential(
            nn.Linear(in_dim, n_labels),
            _make_output_act(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 中文说明
        # 执行前向传播并返回全部三个输出。
        #
        # 返回值：
        #     decoded: 重构的特征（用于计算均方误差损失）
        #     aux_pred: 辅助预测结果
        #     main_pred: 主预测结果（质量最佳）
        """Forward pass returning all three outputs.

        Returns:
            decoded: reconstructed features (for MSE loss)
            aux_pred: auxiliary predictions
            main_pred: main predictions (best quality)
        """
        x_norm = self.input_bn(x)
        x_noisy = self.input_noise(x_norm)

        encoded = self.encoder(x_noisy)

        decoded = self.decoder(self.decoder_dropout(encoded))
        aux_pred = self.aux_head(decoded)

        concat = torch.cat([x_norm, encoded], dim=1)
        concat = self.main_bn(concat)
        concat = self.main_dropout_input(concat)
        mlp_out = self.main_mlp(concat)
        main_pred = self.main_output(mlp_out)

        return decoded, aux_pred, main_pred

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        # 中文说明
        # 仅返回主预测结果（用于推理）。
        #
        # 强制使用 ``eval`` 模式，即使调用者忘记让模型退出训练模式，
        # dropout、高斯噪声和 BatchNorm 的当前批次统计量也绝不会影响预测结果。
        # 退出时恢复原先的模式。
        """Main predictions only (for inference).

        Forces ``eval`` mode so dropout, Gaussian noise, and BatchNorm batch
        statistics never leak into predictions even if the caller forgot to
        switch the model out of training mode. Restores the prior mode on exit.
        """
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                _, _, main_pred = self.forward(x)
            return main_pred
        finally:
            self.train(was_training)
