# src/models/lstm_model.py
"""
Modèle LSTM optimisé pour prédiction de séries temporelles
"""

import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    """
    Modèle LSTM optimisé basé sur l'analyse expérimentale
    """
    
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.0):
        super(LSTMModel, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        
        # Couche LSTM principale
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Couche de sortie
        self.fc = nn.Linear(hidden_size, output_size)
        
        # Initialisation des poids
        self._init_weights()
    
    def _init_weights(self):
        """Initialisation Xavier pour une convergence stable"""
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
    
    def forward(self, x):
        """
        Forward pass du modèle
        
        Args:
            x: Tensor de forme (batch_size, seq_length, input_size)
            
        Returns:
            output: Tensor de forme (batch_size, output_size)
        """
        # Traitement LSTM complet
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Extraction du dernier état caché (last time step)
        # lstm_out[:, -1, :] = dernier pas de temps de chaque séquence
        last_hidden = lstm_out[:, -1, :]
        
        # Projection vers la sortie
        output = self.fc(last_hidden)
        
        return output
    
    def get_model_info(self):
        """Retourne les informations du modèle"""
        return {
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'output_size': self.output_size,
            'total_parameters': sum(p.numel() for p in self.parameters()),
            'trainable_parameters': sum(p.numel() for p in self.parameters() if p.requires_grad)
        }

class LSTMEnsemble(nn.Module):
    """
    Ensemble de modèles LSTM pour améliorer les prédictions
    """
    
    def __init__(self, model_configs, num_models=3):
        super(LSTMEnsemble, self).__init__()
        self.models = nn.ModuleList([
            LSTMModel(**model_configs) for _ in range(num_models)
        ])
    
    def forward(self, x):
        """Forward pass avec moyenne des prédictions"""
        predictions = torch.stack([model(x) for model in self.models])
        return torch.mean(predictions, dim=0)