"""
TempoWiMAE-v2: a foundation model for time-varying wireless channels.

Author: Mina Khadem
Affiliation: Universitat Pompeu Fabra (UPF), Barcelona
Year: 2026
"""

from .model import MODEL_SIZES, TempoWiMAE, TempoWiMAEConfig, TempoWiMAEEncoder, count_parameters, load_pretrained

__version__ = "2.0.0"
__all__ = ["MODEL_SIZES", "TempoWiMAE", "TempoWiMAEConfig", "TempoWiMAEEncoder", "count_parameters", "load_pretrained"]
