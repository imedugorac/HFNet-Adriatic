from models.hfnet import HFNet


def build_model(cfg):
    if cfg.MODEL.NAME != "HFNet":
        raise NotImplementedError(f"Unknown model: {cfg.MODEL.NAME}")

    return HFNet(
        atmo_input_channels=tuple(cfg.MODEL.ATMO_INPUT_CHANNELS),
        atmo_sequence_length=cfg.MODEL.ATMO_SEQUENCE_LENGTH,
        hfo_input_size=cfg.MODEL.HFO_INPUT_SIZE,
        psd_input_size=cfg.MODEL.PSD_INPUT_SIZE,
        output_size=cfg.MODEL.OUTPUT_SIZE,
        dropout=cfg.MODEL.DROPOUT,
        spatial_hidden_channels=cfg.MODEL.SPATIAL_HIDDEN_CHANNELS,
        spatial_mid_channels=cfg.MODEL.SPATIAL_MID_CHANNELS,
        spatial_output_channels=cfg.MODEL.SPATIAL_OUTPUT_CHANNELS,
        temporal_output_channels=cfg.MODEL.TEMPORAL_OUTPUT_CHANNELS,
        temporal_kernel_size=cfg.MODEL.TEMPORAL_KERNEL_SIZE,
        atmo_residual_blocks=cfg.MODEL.ATMO_RESIDUAL_BLOCKS,
        fusion_dim1=cfg.MODEL.FUSION_DIM1,
        fusion_dim2=cfg.MODEL.FUSION_DIM2,
        fusion_residual_blocks=cfg.MODEL.FUSION_RESIDUAL_BLOCKS,
    )
