"""
Métriques d'évaluation pour les modèles de séries temporelles
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, Any

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calcule les métriques d'évaluation pour les prédictions
    
    Args:
        y_true: Valeurs réelles
        y_pred: Prédictions
        
    Returns:
        Dictionnaire avec toutes les métriques
    """
    # Validation des entrées
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true et y_pred doivent avoir la même longueur: {len(y_true)} vs {len(y_pred)}")
    
    if len(y_true) == 0:
        raise ValueError("Les arrays ne peuvent pas être vides")
    
    # Métriques de base
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    # R² ajusté (approximation simple)
    n = len(y_true)
    p = 1  # Nombre de prédicteurs (simplifié)
    r2_adj = 1 - (1 - r2) * (n - 1) / (n - p - 1) if n > p + 1 else r2
    
    # MAPE (Mean Absolute Percentage Error)
    # Éviter division par zéro
    y_true_nonzero = y_true[y_true != 0]
    y_pred_nonzero = y_pred[y_true != 0]
    
    if len(y_true_nonzero) > 0:
        mape = np.mean(np.abs((y_true_nonzero - y_pred_nonzero) / y_true_nonzero)) * 100
    else:
        mape = float('inf')
    
    # Métriques additionnelles
    mean_error = np.mean(y_pred - y_true)  # Biais
    max_error = np.max(np.abs(y_true - y_pred))
    
    # Corrélation
    correlation = np.corrcoef(y_true, y_pred)[0, 1] if len(y_true) > 1 else 0
    
    return {
        'mae': float(mae),
        'mse': float(mse),
        'rmse': float(rmse),
        'r2': float(r2),
        'r2_adj': float(r2_adj),
        'mape': float(mape),
        'mean_error': float(mean_error),
        'max_error': float(max_error),
        'correlation': float(correlation),
        'n_samples': int(n)
    }

def calculate_directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calcule la précision directionnelle (pourcentage de bonnes prédictions de tendance)
    """
    if len(y_true) < 2:
        return 0.0
    
    # Calcul des différences (tendances)
    true_diff = np.diff(y_true)
    pred_diff = np.diff(y_pred)
    
    # Comparaison des signes
    correct_direction = np.sign(true_diff) == np.sign(pred_diff)
    
    return float(np.mean(correct_direction) * 100)

def calculate_forecast_accuracy(y_true: np.ndarray, y_pred: np.ndarray, 
                              seasonal_naive_baseline: np.ndarray = None) -> Dict[str, float]:
    """
    Métriques spécifiques aux prévisions (MASE, etc.)
    """
    metrics = calculate_metrics(y_true, y_pred)
    
    # Précision directionnelle
    metrics['directional_accuracy'] = calculate_directional_accuracy(y_true, y_pred)
    
    # MASE (Mean Absolute Scaled Error) si baseline fournie
    if seasonal_naive_baseline is not None and len(seasonal_naive_baseline) > 0:
        mae_baseline = mean_absolute_error(y_true, seasonal_naive_baseline)
        if mae_baseline != 0:
            metrics['mase'] = metrics['mae'] / mae_baseline
        else:
            metrics['mase'] = float('inf')
    
    return metrics