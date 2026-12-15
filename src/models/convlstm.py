"""ConvLSTM modules for spatio-temporal modeling of longitudinal MRI feature maps."""

from typing import List, Optional, Sequence, Tuple, Union
import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    """Single 2D Convolutional LSTM cell."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        kernel_size: Union[int, Tuple[int, int]] = 3,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        self.kernel_size = kernel_size
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)

        self.conv = nn.Conv2d(
            in_channels=input_dim + hidden_dim,
            out_channels=4 * hidden_dim,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias,
        )
        # Initialize forget gate bias to 1.0 for better long-range gradient flow
        if bias:
            nn.init.zeros_(self.conv.bias)
            with torch.no_grad():
                self.conv.bias[hidden_dim : 2 * hidden_dim].fill_(1.0)

    def init_hidden(
        self,
        batch_size: int,
        spatial_size: Tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, w = spatial_size
        return (
            torch.zeros(batch_size, self.hidden_dim, h, w, device=device, dtype=dtype),
            torch.zeros(batch_size, self.hidden_dim, h, w, device=device, dtype=dtype),
        )

    def forward(
        self,
        input_tensor: torch.Tensor,
        cur_state: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_cur, c_cur = cur_state
        combined = torch.cat([input_tensor, h_cur], dim=1)
        gates = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(gates, self.hidden_dim, dim=1)

        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class ConvLSTM2d(nn.Module):
    """Multi-layer 2D Convolutional LSTM over spatio-temporal sequences [B, T, C, H, W]."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Union[int, Sequence[int]],
        kernel_size: Union[int, Tuple[int, int]] = 3,
        num_layers: Optional[int] = None,
        batch_first: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(hidden_dims, int):
            layers_count = num_layers if num_layers is not None else 1
            hidden_list: List[int] = [hidden_dims] * layers_count
        else:
            hidden_list = list(hidden_dims)
            if num_layers is not None and num_layers != len(hidden_list):
                raise ValueError(
                    f"num_layers ({num_layers}) must match len(hidden_dims) ({len(hidden_list)})"
                )

        self.input_dim = input_dim
        self.hidden_dims = hidden_list
        self.num_layers = len(hidden_list)
        self.batch_first = batch_first

        cells = []
        for idx in range(self.num_layers):
            cur_in_dim = input_dim if idx == 0 else hidden_list[idx - 1]
            cells.append(
                ConvLSTMCell(
                    input_dim=cur_in_dim,
                    hidden_dim=hidden_list[idx],
                    kernel_size=kernel_size,
                    bias=bias,
                )
            )
        self.cell_list = nn.ModuleList(cells)

    def _init_hidden(
        self,
        batch_size: int,
        spatial_size: Tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        return [
            cell.init_hidden(batch_size, spatial_size, device, dtype)
            for cell in self.cell_list
        ]

    def forward(
        self,
        x: torch.Tensor,
        hidden_state: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Args:
            x: [B, T, C, H, W] if batch_first else [T, B, C, H, W]
            hidden_state: Optional list of (h, c) tuples for each layer
        Returns:
            output_seq: [B, T, hidden_dims[-1], H, W] (or [T, B, ...])
            last_states: list of (h_T, c_T) per layer
        """
        if not self.batch_first:
            x = x.permute(1, 0, 2, 3, 4).contiguous()

        b, seq_len, _, h, w = x.shape
        if hidden_state is None:
            hidden_state = self._init_hidden(b, (h, w), x.device, x.dtype)

        cur_layer_input = x
        last_states: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for layer_idx, cell in enumerate(self.cell_list):
            h_state, c_state = hidden_state[layer_idx]
            output_inner = []
            for t in range(seq_len):
                h_state, c_state = cell(cur_layer_input[:, t], (h_state, c_state))
                output_inner.append(h_state)

            layer_output = torch.stack(output_inner, dim=1)
            cur_layer_input = layer_output
            last_states.append((h_state, c_state))

        if not self.batch_first:
            cur_layer_input = cur_layer_input.permute(1, 0, 2, 3, 4).contiguous()

        return cur_layer_input, last_states
