"""Small sequence models used to score future bucket load."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn


class PredictionHeads(nn.Module):
    """Shared classification and conditional-load output heads."""

    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.hotspot_head = nn.Linear(input_size, 1)
        self.get_share_head = nn.Sequential(nn.Linear(input_size, 1), nn.Sigmoid())

    def forward(self, encoded: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.hotspot_head(encoded).squeeze(-1),
            self.get_share_head(encoded).squeeze(-1),
        )


class UtilityHeads(nn.Module):
    """Shared copy-benefit classification and signed-utility heads."""

    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.benefit_head = nn.Linear(input_size, 1)
        self.utility_head = nn.Linear(input_size, 1)

    def forward(self, encoded: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.benefit_head(encoded).squeeze(-1),
            self.utility_head(encoded).squeeze(-1),
        )


class HotBucketLSTM(nn.Module):
    """Predict hotspot persistence probability and future mean GET share."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        effective_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=effective_dropout,
            batch_first=True,
        )
        # Keep these names stable so checkpoints produced before the model
        # comparison remain readable.
        self.hotspot_head = nn.Linear(hidden_size, 1)
        self.get_share_head = nn.Sequential(nn.Linear(hidden_size, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sequence_output, _ = self.lstm(x)
        final_state = sequence_output[:, -1, :]
        return (
            self.hotspot_head(final_state).squeeze(-1),
            self.get_share_head(final_state).squeeze(-1),
        )


class HotBucketUtilityLSTM(nn.Module):
    """Predict whether copying helps and its signed log net utility."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        effective_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=effective_dropout,
            batch_first=True,
        )
        self.benefit_head = nn.Linear(hidden_size, 1)
        self.utility_head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sequence_output, _ = self.lstm(x)
        final_state = sequence_output[:, -1, :]
        return (
            self.benefit_head(final_state).squeeze(-1),
            self.utility_head(final_state).squeeze(-1),
        )


class HotBucketUtilityGRU(nn.Module):
    """A lighter recurrent encoder for direct replication utility."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        effective_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=effective_dropout,
            batch_first=True,
        )
        self.heads = UtilityHeads(hidden_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sequence_output, _ = self.gru(x)
        return self.heads(sequence_output[:, -1, :])


class CausalConvBlock(nn.Module):
    """One residual causal convolution block."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.padding = dilation * (kernel_size - 1)
        self.conv = nn.Conv1d(
            input_channels,
            output_channels,
            kernel_size,
            padding=self.padding,
            dilation=dilation,
        )
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.residual = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Conv1d(input_channels, output_channels, kernel_size=1)
        )
        self.normalization = nn.LayerNorm(output_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        convolved = self.conv(x)
        if self.padding:
            convolved = convolved[:, :, :-self.padding]
        output = self.dropout(self.activation(convolved)) + residual
        return self.normalization(output.transpose(1, 2)).transpose(1, 2)


class HotBucketTCN(nn.Module):
    """A compact causal temporal convolution network."""

    def __init__(
        self,
        input_size: int,
        channels: int = 16,
        levels: int = 2,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        blocks = []
        current_channels = input_size
        for level in range(levels):
            blocks.append(
                CausalConvBlock(
                    current_channels,
                    channels,
                    kernel_size,
                    2**level,
                    dropout,
                )
            )
            current_channels = channels
        self.network = nn.Sequential(*blocks)
        self.heads = PredictionHeads(channels)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        encoded = self.network(x.transpose(1, 2))[:, :, -1]
        return self.heads(encoded)


class HotBucketUtilityTCN(nn.Module):
    """A causal convolution encoder for direct replication utility."""

    def __init__(
        self,
        input_size: int,
        channels: int = 16,
        levels: int = 2,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        blocks = []
        current_channels = input_size
        for level in range(levels):
            blocks.append(
                CausalConvBlock(
                    current_channels,
                    channels,
                    kernel_size,
                    2**level,
                    dropout,
                )
            )
            current_channels = channels
        self.network = nn.Sequential(*blocks)
        self.heads = UtilityHeads(channels)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        encoded = self.network(x.transpose(1, 2))[:, :, -1]
        return self.heads(encoded)


class MixerBlock(nn.Module):
    """Mix information independently across time and feature dimensions."""

    def __init__(
        self,
        sequence_length: int,
        feature_size: int,
        hidden_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.time_norm = nn.LayerNorm(feature_size)
        self.time_mlp = nn.Sequential(
            nn.Linear(sequence_length, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, sequence_length),
        )
        self.feature_norm = nn.LayerNorm(feature_size)
        self.feature_mlp = nn.Sequential(
            nn.Linear(feature_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, feature_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.time_norm(x).transpose(1, 2)
        x = x + self.time_mlp(normalized).transpose(1, 2)
        return x + self.feature_mlp(self.feature_norm(x))


class HotBucketTSMixer(nn.Module):
    """A small all-MLP time-series mixer."""

    def __init__(
        self,
        input_size: int,
        sequence_length: int,
        hidden_size: int = 16,
        blocks: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            *[
                MixerBlock(sequence_length, input_size, hidden_size, dropout)
                for _ in range(blocks)
            ]
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(sequence_length * input_size, hidden_size),
            nn.GELU(),
        )
        self.heads = PredictionHeads(hidden_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.heads(self.projection(self.blocks(x)))


class HotBucketUtilityTSMixer(nn.Module):
    """An all-MLP sequence encoder for direct replication utility."""

    def __init__(
        self,
        input_size: int,
        sequence_length: int,
        hidden_size: int = 16,
        blocks: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            *[
                MixerBlock(sequence_length, input_size, hidden_size, dropout)
                for _ in range(blocks)
            ]
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(sequence_length * input_size, hidden_size),
            nn.GELU(),
        )
        self.heads = UtilityHeads(hidden_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.heads(self.projection(self.blocks(x)))


class HotBucketUtilityMLP(nn.Module):
    """A compact non-recurrent baseline over the complete short history."""

    def __init__(
        self,
        input_size: int,
        sequence_length: int,
        hidden_size: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(sequence_length * input_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
        )
        self.heads = UtilityHeads(hidden_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.heads(self.encoder(x))


class MovingAverage(nn.Module):
    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.pool = nn.AvgPool1d(kernel_size, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left = (self.kernel_size - 1) // 2
        right = self.kernel_size - 1 - left
        padded = torch.cat(
            (
                x[:, :1, :].repeat(1, left, 1),
                x,
                x[:, -1:, :].repeat(1, right, 1),
            ),
            dim=1,
        )
        return self.pool(padded.transpose(1, 2)).transpose(1, 2)


class HotBucketDLinear(nn.Module):
    """A DLinear-style trend/seasonal model adapted to bucket classification."""

    def __init__(
        self,
        input_size: int,
        sequence_length: int,
        moving_average_kernel: int = 3,
    ) -> None:
        super().__init__()
        self.moving_average = MovingAverage(moving_average_kernel)
        self.trend = nn.Linear(sequence_length, 1)
        self.seasonal = nn.Linear(sequence_length, 1)
        self.heads = PredictionHeads(input_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        trend = self.moving_average(x)
        seasonal = x - trend
        encoded = self.trend(trend.transpose(1, 2)).squeeze(-1)
        encoded = encoded + self.seasonal(seasonal.transpose(1, 2)).squeeze(-1)
        return self.heads(encoded)


def build_model(architecture: str, model_config: Dict[str, object]) -> nn.Module:
    if architecture == "lstm":
        return HotBucketLSTM(**model_config)
    if architecture == "utility-lstm":
        return HotBucketUtilityLSTM(**model_config)
    if architecture == "utility-gru":
        return HotBucketUtilityGRU(**model_config)
    if architecture == "utility-tcn":
        return HotBucketUtilityTCN(**model_config)
    if architecture == "utility-tsmixer":
        return HotBucketUtilityTSMixer(**model_config)
    if architecture == "utility-mlp":
        return HotBucketUtilityMLP(**model_config)
    if architecture == "tcn":
        return HotBucketTCN(**model_config)
    if architecture == "tsmixer":
        return HotBucketTSMixer(**model_config)
    if architecture == "dlinear":
        return HotBucketDLinear(**model_config)
    raise ValueError("unknown model architecture: {}".format(architecture))


def load_model_from_checkpoint(checkpoint: Dict[str, object]) -> nn.Module:
    architecture = str(checkpoint.get("architecture", "lstm"))
    model = build_model(architecture, checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model
