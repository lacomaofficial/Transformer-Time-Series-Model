# MVT/configuration.py
from dataclasses import dataclass, field
from typing import List, Dict
import torch

@dataclass
class MVT_Config:
    
    # --- Data Dimensions ---
    ctx: int = 96                  
    hor: int = 30                   
    n_var: int = 11                
    
    # --- Architecture Dimensions---
    edim: int = 384                
    nh: int = 8                    
    nl: int = 8                    
    
    # --- Multi-Scale Patching Configuration ---
    patch_configs: List[Dict[str, int]] = field(default_factory=lambda: [
        {"patch_size": 3, "lookback": 96},   
        {"patch_size": 6, "lookback": 96},   
        {"patch_size": 12, "lookback": 96},  
    ])
    
    # --- Regularization ---
    stochastic_depth_rate: float = 0.01   
    dropout_attn: float = 0.10            
    dropout_ffn: float = 0.10              
    enable_checkpointing: bool = False     
    
    # --- Training Hyperparameters ---
    bs: int = 32                             
    lr: float = 5e-4                         
    weight_decay: float = 1e-4               
    epochs: int = 1000                       
    pat: int = 100                           
    
    # --- Output Configuration ---
    quantiles: List[float] = field(default_factory=lambda: [
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9
    ])
    
    @property
    def dev(self):
        return "cuda" if torch.cuda.is_available() else "cpu"
