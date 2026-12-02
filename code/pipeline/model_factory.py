#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Any

from models import UNet2D, NNUNet2D, SwinUNet

from models.cellsam import CellSAMAdapter
from models.ud_mamba import UDMambaAdapter
from models.cellpose import CellposeAdapter
from models.cellpose_sam import CellposeSAMAdapter
from models.instanseg import InstanSegAdapter

from models.srdtrans import SRDTrans
from models.cycle_uq import CycleUQ
from models.diffusion_denoiser import DiffusionDenoiser
from models.restormer import Restormer
from models.nafnet import NAFNet

from models.reference_free_axial_sr import ReferenceFreeAxialSR
from models.dfcan import DFCAN
from models.swinir import SwinIR
from models.diffusion_sr import DiffusionSR
from models.rdn import RDN

def build_model(
    model_name: str,
    *,
    in_channels: int,
    out_channels: int,
    base_channels: int = 32,
    depth: int = 4,
    img_size: int = 256,
    **kwargs: Any,
):
    name = model_name.lower()

    if name == "unet":
        return UNet2D(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )

    if name == "nnunet":
        return NNUNet2D(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )

    if name in {"swin_unet", "swinunet"}:
        return SwinUNet(
            in_channels=in_channels,
            out_channels=out_channels,
            img_size=img_size,
        )

    if model_name == "cellsam":
        return CellSAMAdapter(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )

    if model_name == "ud_mamba":
        return UDMambaAdapter(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
        )
    
    if model_name == "cellpose":
        return CellposeAdapter(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )
    
    if model_name == "cellpose_sam":
        return CellposeSAMAdapter(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )
    
    if model_name == "instanseg":
        return InstanSegAdapter(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )
    
    if model_name == "srdtrans":
        return SRDTrans(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )

    if model_name == "cycle_uq":
        return CycleUQ(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )
    
    if model_name == "diffusion_denoiser":
        return DiffusionDenoiser(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )
    
    if model_name == "restormer":
        return Restormer(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )

    if model_name == "nafnet":
        return NAFNet(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )
    
    if model_name == "reference_free_axial_sr":
        return ReferenceFreeAxialSR(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )

    if model_name == "dfcan":
        return DFCAN(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )
    
    if model_name == "swinir":
        return SwinIR(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )
    
    if model_name == "diffusion_sr":
        return DiffusionSR(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )
    
    if model_name == "rdn":
        return RDN(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )
        
    raise ValueError(f"Unsupported model_name={model_name}")
