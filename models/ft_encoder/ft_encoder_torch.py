"""
Force/torque (F/T) encoders.

The input is a temporally flattened F/T sequence with six force/torque values per timestep.
Typical input shapes are `(B, input_dim)` or `(input_dim,)`, where `input_dim` must be divisible by 6.
Temporal encoders internally reshape the input to `(B, T, 6)`, where `T = input_dim // 6`.

Supported encoders:
- MLP: directly encodes the flattened F/T vector
- LSTM: reshapes the input as a sequence and applies an LSTM
- TCN: reshapes the input as a sequence and applies a TCN
- Causal Conv: reshapes the input as a sequence and applies causal convolutions
"""

from typing import Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import pdb


class CausalConv1D(nn.Module):
    """Causal 1D convolution with left-only padding."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1,stride: int =1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, padding=0, stride=stride)
        nn.init.kaiming_uniform_(self.conv.weight, nonlinearity='relu')
        nn.init.zeros_(self.conv.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> (B, C, T)
        x = x.transpose(1, 2)
        x = F.pad(x, (self.padding, 0))
        x = self.conv(x)
        return x.transpose(1, 2)  # (B, T, C)


class TemporalBlock(nn.Module):
    """TCN block with two causal convolutions, normalization, activation, dropout, and a residual path."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.conv1 = CausalConv1D(in_channels, out_channels, kernel_size, dilation)
        self.norm1 = nn.LayerNorm(out_channels)
        self.conv2 = CausalConv1D(out_channels, out_channels, kernel_size, dilation)
        self.norm2 = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
        
        self.downsample = None
        if in_channels != out_channels:
            self.downsample = nn.Conv1d(in_channels, out_channels, 1)
            nn.init.kaiming_uniform_(self.downsample.weight, nonlinearity='relu')
            nn.init.zeros_(self.downsample.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.dropout(F.relu(self.norm1(self.conv1(x))))
        out = self.dropout(F.relu(self.norm2(self.conv2(out))))
        if self.downsample:
            residual = self.downsample(residual.transpose(1, 2)).transpose(1, 2)
        return F.relu(out + residual)


class FTMLPEncoder(nn.Module):
    """
    MLP encoder.

    Input: `(B, input_dim)` or `(input_dim,)`
    Output: `(B, output_dim)` or `(output_dim,)`
    """
    def __init__(self, input_dim: int = 600, hidden_dims: Tuple[int, ...] = (256, 128), output_dim: int = 128):
        super().__init__()
        layers = []
        in_dim = input_dim
        for i, dim in enumerate(hidden_dims):
            layers.append(nn.Linear(in_dim, dim))
            layers.append(nn.LayerNorm(dim))
            layers.append(nn.ReLU())
            in_dim = dim
        self.mlp = nn.Sequential(*layers)
        self.output_proj = nn.Linear(hidden_dims[-1], output_dim)
        self.output_dim = output_dim
        
        # Kaiming initialization for ReLU layers.
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)
        nn.init.kaiming_uniform_(self.output_proj.weight, nonlinearity='relu')
        nn.init.zeros_(self.output_proj.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = x.dim() == 1
        if squeeze:
            x = x.unsqueeze(0)
        x = self.mlp(x)
        x = self.output_proj(x)
        return x.squeeze(0) if squeeze else x


class FTLSTMEncoder(nn.Module):
    """
    LSTM encoder.

    The input is reshaped to `(B, T, 6)`, where `T = input_dim // 6`.
    Output: `(B, output_dim)` or `(output_dim,)`
    """
    def __init__(self, input_dim: int = 6, hidden_dim: int = 128, output_dim: int = 128, num_layers: int = 1):
        super().__init__()
        self.input_dim = input_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        self.output_dim = output_dim
        
        nn.init.kaiming_uniform_(self.output_proj.weight, nonlinearity='relu')
        nn.init.zeros_(self.output_proj.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = x.dim() == 1
        if squeeze:
            x = x.unsqueeze(0)
        
        # (B, input_dim) -> (B, T, 6)
        B = x.shape[0]
        x = x.reshape(B, -1, self.input_dim)
        
        lstm_out, _ = self.lstm(x)  # (B, T, hidden_dim)
        x = self.output_proj(lstm_out[:, -1, :])  # Use the final timestep.
        
        return x.squeeze(0) if squeeze else x


class FTTCNEncoder(nn.Module):
    """
    TCN encoder.

    The input is reshaped to `(B, T, 6)`, where `T = input_dim // 6`.
    Output: `(B, output_dim)` or `(output_dim,)`
    """
    def __init__(
        self,
        input_dim: int = 6,
        output_dim: int = 64,
        num_channels: Sequence[int] = (32, 64, 32),
        kernel_size: int = 3,
        dropout: float = 0.1,
        pooling: str = 'last'  # 'last', 'mean', 'max'

    ):
        super().__init__()
        self.input_dim = input_dim
        self.pooling = pooling
        self.output_dim = output_dim
        
        # Build the TCN blocks.
        self.blocks = nn.ModuleList()
        in_ch = input_dim
        for i, out_ch in enumerate(num_channels):
            self.blocks.append(TemporalBlock(in_ch, out_ch, kernel_size, dilation=2**i, dropout=dropout))
            in_ch = out_ch
        
        self.output_proj = nn.Linear(num_channels[-1], output_dim)
        self.output_norm = nn.LayerNorm(output_dim)
        
        nn.init.kaiming_uniform_(self.output_proj.weight, nonlinearity='relu')
        nn.init.zeros_(self.output_proj.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = x.dim() == 1
        if squeeze:
            x = x.unsqueeze(0)
        
        # (B, input_dim) -> (B, T, 6)
        B = x.shape[0]
        x = x.reshape(B, -1, self.input_dim)
        
        for block in self.blocks:
            x = block(x)
        
        # Pooling
        if self.pooling == 'last':
            x = x[:, -1, :]
        elif self.pooling == 'mean':
            x = x.mean(dim=1)
        elif self.pooling == 'max':
            x = x.max(dim=1)[0]
        
        x = self.output_norm(self.output_proj(x))
        
        return x.squeeze(0) if squeeze else x

class FTCausalConvEncoder(nn.Module):
    """
    Causal-convolution F/T encoder.

    The input is reshaped to `(B, T, 6)` and passed through multiple stride-2 causal convolutions.
    Features at the final temporal position are used as the output.
    """
    def __init__(self, output_dim):
        """
        Force encoder taken from self-supervised code.
        """
        super().__init__()
        self.output_dim = output_dim
        self.input_dim = 6

        self.frc_encoder = nn.Sequential(
        CausalConv1D(6, 32, kernel_size=3, dilation=1, stride=1),
        nn.LeakyReLU(0.1, inplace=True),
        CausalConv1D(32, 64, kernel_size=3, dilation=2, stride=1),
        nn.LeakyReLU(0.1, inplace=True),
        CausalConv1D(64, 64, kernel_size=3, dilation=4, stride=1),
        nn.LeakyReLU(0.1, inplace=True),
        CausalConv1D(64, 128, kernel_size=3, dilation=8, stride=1),
        nn.LeakyReLU(0.1, inplace=True),
        CausalConv1D(128, self.output_dim, kernel_size=3, dilation=16, stride=1),
        nn.LeakyReLU(0.1, inplace=True),
    )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = x.dim() == 1
        if squeeze:
            x = x.unsqueeze(0)
        
        # (B, input_dim) -> (B, T, 6)
        B = x.shape[0]
        x = x.reshape(B, -1, self.input_dim)
        x =  self.frc_encoder(x)

        x = x[:, -1, :]

        return x.squeeze(0) if squeeze else x

class FTEncoder(nn.Module):
    """
    Unified F/T encoder interface.

    Input: flattened F/T data with shape `(B, input_dim)` or `(input_dim,)`
    Output: encoded features with shape `(B, output_dim)` or `(output_dim,)`

    Args:
        encoder_type: one of 'mlp', 'lstm', 'tcn', or 'causal_conv'
        input_dim: flattened F/T input dimension; must be divisible by 6
        output_dim: output feature dimension
        **kwargs: additional arguments passed to the selected encoder
    """
    def __init__(
        self,
        encoder_type: str = 'mlp',
        input_dim: int = 600,
        mlp_hidden_dim: Tuple[int, ...] = (256,128),
        lstm_hidden_dim: int = 64,
        tcn_num_channels:Tuple[int, ...] = (32, 64, 64, 128),
        output_dim: int = 64,
        **kwargs
    ):
        super().__init__()
        self.encoder_type = encoder_type
        print(f"\033[92mInitializing FTEncoder with type '{encoder_type}' and output_dim={output_dim}\033[0m")
        
        if encoder_type == 'mlp':
            self.encoder = FTMLPEncoder(input_dim=input_dim, hidden_dims=mlp_hidden_dim, output_dim=output_dim)
        elif encoder_type == 'lstm':
            self.encoder = FTLSTMEncoder(
                input_dim=6,  # Each timestep always contains six F/T channels.
                hidden_dim=lstm_hidden_dim,
                output_dim=output_dim,
                num_layers=kwargs.get('lstm_num_layers', 2)
            )
        elif encoder_type == 'tcn':
            self.encoder = FTTCNEncoder(
                input_dim=6,
                num_channels=tcn_num_channels,
                output_dim=output_dim,
                kernel_size=kwargs.get('kernel_size', 3),
                dropout=kwargs.get('dropout', 0.1),
                pooling=kwargs.get('pooling', 'last')
            )
        elif encoder_type == 'causal_conv':
            self.encoder = FTCausalConvEncoder(output_dim=output_dim)
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}. Use 'mlp', 'lstm', 'tcn', or 'causal_conv'")
        
        self.output_dim = self.encoder.output_dim
        self.input_dim = input_dim
    
    def forward(self, ft_data: torch.Tensor) -> torch.Tensor:
        """
        Args:
            ft_data: flattened F/T data with shape `(B, input_dim)` or `(input_dim,)`
        Returns:
            Encoded features with shape `(B, output_dim)` or `(output_dim,)`
        """
        if ft_data.dim() == 1:
            ft_data = ft_data[-self.input_dim:]
        else:
            ft_data = ft_data[:, -self.input_dim:]
        return self.encoder(ft_data)


if __name__ == "__main__":
    print("Testing FT Encoders (Simplified PyTorch)")
    print("=" * 50)
    
    batch_size = 4
    ft_steps = 60
    ft_flat_dim = ft_steps * 6
    ft_data_batched = torch.randn(batch_size, ft_flat_dim)
    ft_data_single = torch.randn(ft_flat_dim)
    
    for enc_type in ['mlp', 'lstm', 'tcn', 'causal_conv']:
        print(f"\n{enc_type.upper()} Encoder:")
        encoder = FTEncoder(input_dim=ft_data_batched.shape[1],encoder_type=enc_type, output_dim=64)
        encoder.eval()
        
        out_b = encoder(ft_data_batched)
        out_s = encoder(ft_data_single)
        print(f"  Batched: {ft_data_batched.shape} -> {out_b.shape}")
        print(f"  Single:  {ft_data_single.shape} -> {out_s.shape}")
        print(f"  Output dim: {encoder.output_dim}")
    
    print("\n" + "=" * 50)
    print("All tests passed!")
