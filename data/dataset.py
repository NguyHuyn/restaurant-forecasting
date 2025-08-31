
# src/data/dataset.py
"""
Dataset personnalisé pour séries temporelles LSTM
"""

import torch
from torch.utils.data import Dataset
import numpy as np

class TimeseriesDataset(Dataset):
    def __init__(self, X, y, seq_length, horizon=7):  # horizon = 7 pour multi-output
        self.X = X
        self.y = y
        self.seq_length = seq_length
        self.horizon = horizon  # Nombre de jours à prédire
        
    def __len__(self):
        return len(self.X) - self.seq_length - self.horizon + 1
    
    def __getitem__(self, idx):
        # Séquence d'entrée
        x_seq = self.X[idx:idx + self.seq_length]
        
        # CORRECTION: Target = les 7 prochains jours
        y_target = self.y[idx + self.seq_length:idx + self.seq_length + self.horizon]
        
        return torch.FloatTensor(x_seq), torch.FloatTensor(y_target)

class MultiStepTimeseriesDataset(Dataset):
    """
    Dataset pour prédiction multi-step avec différents horizons
    """
    
    def __init__(self, X, y, seq_length, horizons=[1, 3, 7]):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.seq_length = seq_length
        self.horizons = horizons
        self.max_horizon = max(horizons)
    
    def __len__(self):
        return len(self.X) - self.seq_length - self.max_horizon + 1
    
    def __getitem__(self, idx):
        x_seq = self.X[idx:idx + self.seq_length]
        
        # Prédictions à différents horizons
        y_multi = {}
        for h in self.horizons:
            y_multi[f'horizon_{h}'] = self.y[idx + self.seq_length:idx + self.seq_length + h]
        
        return x_seq, y_multi