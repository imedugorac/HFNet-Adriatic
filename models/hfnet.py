import torch
import torch.nn as nn


def _conv1d_output_length(length, kernel_size, stride=1, padding=0, dilation=1):
    return ((length + (2 * padding) - (dilation * (kernel_size - 1)) - 1) // stride) + 1


class HFNet(nn.Module):
    def __init__(
        self,
        atmo_input_channels=(8, 4, 4, 4, 1, 4),
        atmo_sequence_length=96,
        hfo_input_size=1440,
        psd_input_size=61,
        output_size=3,
        dropout=0.1,
        spatial_hidden_channels=64,
        spatial_mid_channels=256,
        spatial_output_channels=512,
        temporal_output_channels=256,
        temporal_kernel_size=5,
        atmo_residual_blocks=2,
        fusion_dim1=512,
        fusion_dim2=8192,
        fusion_residual_blocks=4,
    ):
        super().__init__()

        if len(atmo_input_channels) != 6:
            raise ValueError(f"HFNet expects 6 atmospheric inputs, got {len(atmo_input_channels)}.")

        temporal_output_length = _conv1d_output_length(atmo_sequence_length, temporal_kernel_size)
        if temporal_output_length <= 0:
            raise ValueError(
                "Temporal kernel size is too large for the configured atmospheric sequence length."
            )

        self.atmo_sequence_length = atmo_sequence_length
        self.hfo_input_size = hfo_input_size
        self.psd_input_size = psd_input_size

        self.atmo_spatial = nn.ModuleList()
        for input_channels in atmo_input_channels:
            self.atmo_spatial.append(
                nn.Sequential(
                    nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
                    nn.Conv3d(
                        input_channels,
                        spatial_hidden_channels,
                        kernel_size=(2, 3, 3),
                        stride=(2, 3, 3),
                    ),
                    nn.ReLU(),
                    nn.Dropout3d(dropout),
                    nn.Conv3d(
                        spatial_hidden_channels,
                        spatial_mid_channels,
                        kernel_size=(1, 3, 3),
                        stride=(1, 3, 3),
                    ),
                    nn.ReLU(),
                    nn.Dropout3d(dropout),
                    nn.Conv3d(spatial_mid_channels, spatial_output_channels, kernel_size=(1, 3, 4)),
                )
            )

        temporal_input_channels = spatial_output_channels * len(atmo_input_channels)
        spatial_feature_size = temporal_output_channels * temporal_output_length

        self.atmo_temporal = nn.Conv1d(
            temporal_input_channels,
            temporal_output_channels,
            kernel_size=temporal_kernel_size,
        )
        self.atmo = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(temporal_output_channels, temporal_output_channels, kernel_size=1),
                    nn.SELU(),
                    nn.Dropout1d(dropout),
                )
                for _ in range(atmo_residual_blocks)
            ]
        )

        self.atmo_ssh_input = nn.Linear(hfo_input_size, fusion_dim1)
        self.atmo_ssh_spectrum = nn.Linear(psd_input_size, fusion_dim1)
        self.atmo_ssh_spatial = nn.Linear(spatial_feature_size, fusion_dim1)
        self.atmo_ssh_residual = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(3 * fusion_dim1, 3 * fusion_dim1),
                    nn.SELU(),
                    nn.Dropout(dropout),
                )
                for _ in range(fusion_residual_blocks)
            ]
        )
        self.atmo_ssh_output = nn.Linear(3 * fusion_dim1, fusion_dim2)
        self.final = nn.Linear(fusion_dim2, output_size)

    def _validate_1d_inputs(self, sshhf_input, sshhf_spectrum):
        if sshhf_input.size(1) != self.hfo_input_size:
            raise ValueError(
                f"Expected sshhf_input length {self.hfo_input_size}, got {sshhf_input.size(1)}."
            )
        if sshhf_spectrum.size(1) != self.psd_input_size:
            raise ValueError(
                f"Expected sshhf_spectrum length {self.psd_input_size}, got {sshhf_spectrum.size(1)}."
            )

    def _encode_atmo_input(self, x, module_idx):
        if isinstance(x, tuple):
            u_tensor, v_tensor = x
            x = torch.cat([u_tensor.contiguous(), v_tensor.contiguous()], dim=2)

        if x.ndim == 4:
            x = x[:, :, None]

        x = x.contiguous().permute(0, 2, 1, 3, 4).contiguous()
        x = self.atmo_spatial[module_idx](x)
        return x.squeeze(4).squeeze(3)

    def forward(self, rh, u, v, Ri, t, msl, z, sshhf_input, sshhf_spectrum):
        batch_size = rh.shape[0]
        self._validate_1d_inputs(sshhf_input, sshhf_spectrum)

        encodings = []
        for module_idx, x in enumerate(((u, v), rh, Ri, t, msl, z)):
            encodings.append(self._encode_atmo_input(x, module_idx))

        x = torch.cat(encodings, dim=1)
        x = x.reshape(batch_size, x.size(1), -1)
        if x.size(-1) != self.atmo_sequence_length:
            raise ValueError(
                f"Expected atmospheric sequence length {self.atmo_sequence_length}, got {x.size(-1)}."
            )
        x = self.atmo_temporal(x)
        for layer in self.atmo:
            x = x + layer(x)
        features_from_2d_inputs = x.reshape(batch_size, -1)

        x = torch.cat(
            (
                self.atmo_ssh_input(sshhf_input),
                self.atmo_ssh_spectrum(sshhf_spectrum),
                self.atmo_ssh_spatial(features_from_2d_inputs),
            ),
            dim=1,
        )
        for layer in self.atmo_ssh_residual:
            x = x + layer(x)
        x = self.atmo_ssh_output(x)
        x = self.final(x)
        return x
