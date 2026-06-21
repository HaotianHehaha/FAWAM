'''
Fuse force features directly with action patches using AdaLN-Zero.
'''

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from diffusers.models.attention import FeedForward
from diffusers.models.normalization import AdaLayerNormSingle, RMSNorm
from diffusers.utils.torch_utils import maybe_allow_in_graph


class ActionRotaryPosEmbed(nn.Module):
    def __init__(
        self,
        dim: int,
        base_seq_length: int = 57,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()

        self.dim = dim
        self.base_seq_length = base_seq_length
        self.theta = theta

    def forward(
        self,
        hidden_states: torch.Tensor,
        seq_length: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        grid = torch.arange(seq_length, dtype=torch.float32, device=hidden_states.device).unsqueeze(0)
        grid = grid / self.base_seq_length
        grid = grid.unsqueeze(-1)

        start = 1.0
        end = self.theta
        freqs = self.theta ** torch.linspace(
            math.log(start, self.theta),
            math.log(end, self.theta),
            self.dim // 2,
            device=hidden_states.device,
            dtype=torch.float32,
        )
        freqs = freqs * math.pi / 2.0
        freqs = freqs * (grid * 2 - 1)

        cos_freqs = freqs.cos().repeat_interleave(2, dim=-1)
        sin_freqs = freqs.sin().repeat_interleave(2, dim=-1)

        if self.dim % 2 != 0:
            cos_padding = torch.ones_like(cos_freqs[:, :, : self.dim % 2])
            sin_padding = torch.zeros_like(sin_freqs[:, :, : self.dim % 2])
            cos_freqs = torch.cat([cos_padding, cos_freqs], dim=-1)
            sin_freqs = torch.cat([sin_padding, sin_freqs], dim=-1)

        return cos_freqs, sin_freqs


@maybe_allow_in_graph
class ActionTransformerBlock(nn.Module):
    r"""
    Action block conditioned on video tokens and a single/global force token.
    The force token is converted to AdaLN-zero style shift/scale/gate values
    and broadcast across the action sequence.
    """

    def __init__(
        self,
        attention_class,
        attention_args,
        dim: int = 512,
        num_attention_heads: int = 16,
        attention_head_dim: int = 32,
        cross_attention_dim: int = 2048,
        qk_norm: str = "rms_norm_across_heads",
        activation_fn: str = "gelu-approximate",
        attention_bias: bool = True,
        attention_out_bias: bool = True,
        eps: float = 1e-6,
        elementwise_affine: bool = False,
        ft_feature_dim: int = 256,  # Must match the F/T feature dimension.
    ):
        super().__init__()

        self.norm1 = RMSNorm(dim, eps=eps, elementwise_affine=elementwise_affine)
        self.attn1 = attention_class(
            **(attention_args[0]),
        )

        self.norm2 = RMSNorm(dim, eps=eps, elementwise_affine=elementwise_affine)
        self.attn2 = attention_class(
            **(attention_args[1]),
        )

        self.ff = FeedForward(dim, activation_fn=activation_fn)

        self.scale_shift_table = nn.Parameter(torch.randn(6, dim) / dim**0.5)

        # AdaLN-zero style conditioning from a single/global force token.
        self.ft_norm = RMSNorm(ft_feature_dim, eps=eps, elementwise_affine=elementwise_affine)
        self.ft_adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(ft_feature_dim, 6 * dim),
        )
        nn.init.zeros_(self.ft_adaLN_modulation[-1].weight)
        nn.init.zeros_(self.ft_adaLN_modulation[-1].bias)

    def _get_force_condition(
        self,
        ft_encoder_hidden_states: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if ft_encoder_hidden_states is None:
            return None

        if ft_encoder_hidden_states.dim() == 2:
            ft_condition = ft_encoder_hidden_states
        elif ft_encoder_hidden_states.dim() == 3:
            # Support both the common [B, 1, C] case and longer force token sequences.
            if ft_encoder_hidden_states.shape[1] == 1:
                ft_condition = ft_encoder_hidden_states[:, 0]
            else:
                ft_condition = ft_encoder_hidden_states.mean(dim=1)
        else:
            raise ValueError(
                "ft_encoder_hidden_states should have shape [B, C] or [B, L, C], "
                f"got {tuple(ft_encoder_hidden_states.shape)}"
            )

        return self.ft_norm(ft_condition)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        ft_encoder_hidden_states: Optional[torch.Tensor] = None,
        ft_encoder_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        batch_size = hidden_states.size(0)
        norm_hidden_states = self.norm1(hidden_states)

        num_ada_params = self.scale_shift_table.shape[0]
        ada_values = self.scale_shift_table[None, None] + temb.reshape(batch_size, temb.size(1), num_ada_params, -1)

        ft_condition = self._get_force_condition(ft_encoder_hidden_states)
        if ft_condition is not None:
            ft_ada_values = self.ft_adaLN_modulation(ft_condition)
            ft_ada_values = ft_ada_values.view(batch_size, 1, num_ada_params, -1)
            ada_values = ada_values + ft_ada_values

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = ada_values.unbind(dim=2)
        norm_hidden_states = norm_hidden_states * (1 + scale_msa) + shift_msa

        attn_hidden_states = self.attn1(
            hidden_states=norm_hidden_states,
            encoder_hidden_states=None,
            image_rotary_emb=rotary_emb,
            n_view=1,
        )
        hidden_states = hidden_states + attn_hidden_states * gate_msa

        attn_hidden_states = self.attn2(
            hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            image_rotary_emb=None,
            attention_mask=encoder_attention_mask,
            n_view=1,
        )
        hidden_states = hidden_states + attn_hidden_states

        norm_hidden_states = self.norm2(hidden_states) * (1 + scale_mlp) + shift_mlp

        ff_output = self.ff(norm_hidden_states)
        hidden_states = hidden_states + ff_output * gate_mlp

        return hidden_states


def add_action_expert_ft(
    self,
    num_layers: int = 28,
    inner_dim: int = 2048,
    activation_fn: str = "gelu",
    norm_eps: float = 1e-6,
    action_in_channels: int = 14,
    action_out_channels: int = None,
    action_num_attention_heads: int = 16,
    action_attention_head_dim: int = 32,
    action_rope_dim: int = None,
    action_final_embeddings: bool = True,
    learnable_action_state: bool = False,
    norm_elementwise_affine: bool = False,
    attention_bias: bool = True,
    attention_out_bias: bool = True,
    qk_norm: str = "rms_norm_across_heads",
    attention_class=None,
    attention_processor=None,
    ft_inner_dim=512,
    state_in_channels: int = None,
    **kwargs,
):

    del kwargs

    if action_out_channels is None:
        action_out_channels = action_in_channels

    self.action_inner_dim = action_num_attention_heads * action_attention_head_dim
    self.state_in_channels = action_in_channels if state_in_channels is None else state_in_channels

    self.learnable_action_state = learnable_action_state
    if self.learnable_action_state:
        self.action_state = nn.Parameter(torch.randn(1, 1, action_in_channels))

    self.action_proj_in = nn.Linear(action_in_channels, self.action_inner_dim)
    self.state_proj_in = nn.Sequential(
        nn.Linear(self.state_in_channels, self.action_inner_dim//2),
        nn.SiLU(),
        nn.Linear(self.action_inner_dim//2, self.action_inner_dim),
    )
    self.action_scale_shift_table = nn.Parameter(torch.randn(2, self.action_inner_dim) / self.action_inner_dim**0.5)
    self.action_time_embed = AdaLayerNormSingle(self.action_inner_dim, use_additional_conditions=False)

    if action_rope_dim is None:
        action_rope_dim = self.action_inner_dim

    self.action_rope = ActionRotaryPosEmbed(
        dim=action_rope_dim,
        base_seq_length=57,
        theta=10000.0,
    )

    attention_args = []
    attention_args.append(
        dict(
            query_dim=self.action_inner_dim,
            heads=action_num_attention_heads,
            kv_heads=action_num_attention_heads,
            dim_head=action_attention_head_dim,
            bias=attention_bias,
            cross_attention_dim=None,
            out_bias=attention_out_bias,
            qk_norm=qk_norm,
            processor=attention_processor,
        )
    )
    attention_args.append(
        dict(
            query_dim=self.action_inner_dim,
            heads=action_num_attention_heads,
            kv_heads=action_num_attention_heads,
            dim_head=action_attention_head_dim,
            bias=attention_bias,
            cross_attention_dim=inner_dim,
            out_bias=attention_out_bias,
            qk_norm=qk_norm,
            processor=attention_processor,
        )
    )

    self.action_blocks = nn.ModuleList(
        [
            ActionTransformerBlock(
                attention_class=attention_class,
                attention_args=attention_args,
                dim=self.action_inner_dim,
                num_attention_heads=action_num_attention_heads,
                attention_head_dim=action_attention_head_dim,
                cross_attention_dim=inner_dim,
                qk_norm=qk_norm,
                activation_fn=activation_fn,
                attention_bias=attention_bias,
                attention_out_bias=attention_out_bias,
                eps=norm_eps,
                elementwise_affine=norm_elementwise_affine,
                ft_feature_dim=ft_inner_dim,
            )
            for _ in range(num_layers)
        ]
    )

    self.action_proj_out = nn.Linear(self.action_inner_dim, action_out_channels)
    self.action_final_embeddings = action_final_embeddings
    if not self.action_final_embeddings:
        self.action_proj_extra = nn.Linear(self.action_inner_dim, self.action_inner_dim)

    self.action_norm_out = nn.LayerNorm(self.action_inner_dim, eps=1e-6, elementwise_affine=False)


def preprocessing_action_states(
    self,
    action_states: torch.Tensor = None,
    action_timestep: torch.LongTensor = None,
    history_action_state: torch.Tensor = None,
):

    assert self.action_expert is True
    assert action_states is not None and action_timestep is not None

    batch_size = action_states.shape[0]
    action_seq_length = action_states.shape[1]
    total_seq_length = action_seq_length

    if getattr(self, "learnable_action_state") and self.learnable_action_state:
        action_states = self.action_state.repeat(batch_size, action_seq_length, 1).to(
            dtype=action_states.dtype,
            device=action_states.device,
        )

    action_hidden_states = self.action_proj_in(action_states)

    if history_action_state is not None:
        state_hidden_states = self.state_proj_in(history_action_state)
        action_hidden_states = torch.cat((state_hidden_states, action_hidden_states), dim=1)
        total_seq_length += history_action_state.shape[1]

    if action_timestep.shape[1] != total_seq_length:
        raise ValueError(
            f"action_timestep length {action_timestep.shape[1]} does not match total action sequence length {total_seq_length}"
        )

    action_rotary_emb = self.action_rope(action_hidden_states, total_seq_length)

    action_temb, action_embedded_timestep = self.action_time_embed(
        action_timestep.flatten(),
        batch_size=batch_size,
        hidden_dtype=action_hidden_states.dtype,
    )

    action_temb = action_temb.view(batch_size, -1, action_temb.size(-1))
    action_embedded_timestep = action_embedded_timestep.view(batch_size, -1, action_embedded_timestep.size(-1))

    return action_temb, action_embedded_timestep, action_rotary_emb, action_hidden_states
