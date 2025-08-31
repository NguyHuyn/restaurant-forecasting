"""
Outils de visualisation pour les résultats LSTM
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
import warnings

# Configuration des graphiques
plt.style.use('default')
sns.set_palette("husl")

def plot_predictions_vs_actual(y_true: np.ndarray, y_pred: np.ndarray, 
                              title: str = "Prédictions vs Réalité",
                              figsize: Tuple[int, int] = (12, 8)) -> plt.Figure:
    """
    Graphique de comparaison prédictions vs réalité
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Série temporelle
    ax1.plot(y_true, label='Réel', marker='o', linewidth=2)
    ax1.plot(y_pred, label='Prédit', marker='s', alpha=0.7, linewidth=2)
    ax1.set_title(f"{title} - Série Temporelle")
    ax1.set_xlabel("Temps")
    ax1.set_ylabel("Valeur")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Scatter plot
    ax2.scatter(y_true, y_pred, alpha=0.6)
    
    # Ligne de référence y=x
    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, label='Parfait')
    
    ax2.set_xlabel("Valeurs Réelles")
    ax2.set_ylabel("Prédictions")
    ax2.set_title("Corrélation Prédictions-Réalité")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_training_results_summary(results: List[Dict[str, Any]], 
                                figsize: Tuple[int, int] = (15, 10)) -> plt.Figure:
    """
    Graphique récapitulatif des résultats d'entraînement
    """
    # Extraction des métriques valides
    valid_results = [r for r in results if 'metrics' in r]
    if not valid_results:
        raise ValueError("Aucun résultat valide à visualiser")
    
    windows = range(1, len(valid_results) + 1)
    mae_scores = [r['metrics']['mae'] for r in valid_results]
    r2_scores = [r['metrics']['r2'] for r in valid_results]
    training_times = [r.get('training_time', 0) for r in valid_results]
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
    
    # 1. Evolution MAE
    ax1.plot(windows, mae_scores, marker='o', linewidth=2, color='red')
    ax1.axhline(y=np.mean(mae_scores), color='red', linestyle='--', alpha=0.7, 
                label=f'Moyenne: {np.mean(mae_scores):.3f}')
    ax1.set_title("Évolution MAE par Fenêtre")
    ax1.set_xlabel("Fenêtre")
    ax1.set_ylabel("MAE")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Evolution R²
    ax2.plot(windows, r2_scores, marker='s', linewidth=2, color='blue')
    ax2.axhline(y=np.mean(r2_scores), color='blue', linestyle='--', alpha=0.7,
                label=f'Moyenne: {np.mean(r2_scores):.3f}')
    ax2.set_title("Évolution R² par Fenêtre")
    ax2.set_xlabel("Fenêtre")
    ax2.set_ylabel("R²")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Distribution MAE
    ax3.hist(mae_scores, bins=min(15, len(mae_scores)//2 + 1), alpha=0.7, color='red')
    ax3.axvline(x=np.mean(mae_scores), color='darkred', linestyle='--', linewidth=2)
    ax3.set_title("Distribution des MAE")
    ax3.set_xlabel("MAE")
    ax3.set_ylabel("Fréquence")
    
    # 4. Temps d'entraînement
    ax4.bar(windows, training_times, alpha=0.7, color='green')
    ax4.set_title("Temps d'Entraînement par Fenêtre")
    ax4.set_xlabel("Fenêtre")
    ax4.set_ylabel("Temps (s)")
    
    plt.tight_layout()
    return fig

def plot_forecast_with_confidence(y_true: np.ndarray, y_pred: np.ndarray,
                                 confidence_interval: Dict[str, np.ndarray] = None,
                                 title: str = "Prévision avec Intervalle de Confiance",
                                 figsize: Tuple[int, int] = (12, 6)) -> plt.Figure:
    """
    Graphique de prévision avec intervalle de confiance
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    time_points = range(len(y_true))
    
    # Valeurs réelles
    ax.plot(time_points, y_true, 'o-', label='Réel', linewidth=2, markersize=6)
    
    # Prédictions
    ax.plot(time_points, y_pred, 's-', label='Prédit', linewidth=2, markersize=6, alpha=0.8)
    
    # Intervalle de confiance
    if confidence_interval is not None:
        confidence_level = confidence_interval.get('confidence_level', 0.95)
        ax.fill_between(time_points, 
                       confidence_interval['lower'], 
                       confidence_interval['upper'],
                       alpha=0.2, label=f'IC {confidence_level*100:.0f}%')
    
    ax.set_title(title)
    ax.set_xlabel("Horizon de Prédiction")
    ax.set_ylabel("Valeur")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def create_performance_dashboard(training_results: List[Dict[str, Any]], 
                               latest_prediction: Dict[str, Any] = None,
                               figsize: Tuple[int, int] = (16, 12)) -> plt.Figure:
    """
    Dashboard complet des performances
    """
    fig = plt.figure(figsize=figsize)
    
    # Layout du dashboard
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # Extraction des données
    valid_results = [r for r in training_results if 'metrics' in r]
    if not valid_results:
        fig.text(0.5, 0.5, "Aucune donnée à visualiser", 
                ha='center', va='center', fontsize=16)
        return fig
    
    mae_scores = [r['metrics']['mae'] for r in valid_results]
    r2_scores = [r['metrics']['r2'] for r in valid_results]
    
    # 1. Évolution des performances (ligne du haut)
    ax1 = fig.add_subplot(gs[0, :])
    windows = range(1, len(valid_results) + 1)
    
    ax1_twin = ax1.twinx()
    line1 = ax1.plot(windows, mae_scores, 'r-o', label='MAE', linewidth=2)
    line2 = ax1_twin.plot(windows, r2_scores, 'b-s', label='R²', linewidth=2)
    
    ax1.set_xlabel("Fenêtre d'Entraînement")
    ax1.set_ylabel("MAE", color='red')
    ax1_twin.set_ylabel("R²", color='blue')
    ax1.tick_params(axis='y', labelcolor='red')
    ax1_twin.tick_params(axis='y', labelcolor='blue')
    ax1.set_title("Évolution des Performances par Fenêtre", fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 2. Histogramme MAE (milieu gauche)
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.hist(mae_scores, bins=min(10, len(mae_scores)//2 + 1), alpha=0.7, color='red')
    ax2.axvline(x=np.mean(mae_scores), color='darkred', linestyle='--', linewidth=2)
    ax2.set_title("Distribution MAE")
    ax2.set_xlabel("MAE")
    ax2.set_ylabel("Fréquence")
    
    # 3. Histogramme R² (milieu centre)
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.hist(r2_scores, bins=min(10, len(r2_scores)//2 + 1), alpha=0.7, color='blue')
    ax3.axvline(x=np.mean(r2_scores), color='darkblue', linestyle='--', linewidth=2)
    ax3.set_title("Distribution R²")
    ax3.set_xlabel("R²")
    ax3.set_ylabel("Fréquence")
    
    # 4. Box plot comparaison (milieu droite)
    ax4 = fig.add_subplot(gs[1, 2])
    box_data = [mae_scores, [score * 10 for score in r2_scores]]  # Scale R² for visualization
    bp = ax4.boxplot(box_data, labels=['MAE', 'R²×10'], patch_artist=True)
    bp['boxes'][0].set_facecolor('red')
    bp['boxes'][1].set_facecolor('blue')
    ax4.set_title("Distribution Comparée")
    ax4.set_ylabel("Valeur")
    
    # 5. Dernière prédiction (bas)
    if latest_prediction is not None:
        ax5 = fig.add_subplot(gs[2, :])
        pred = latest_prediction['predictions']
        time_points = range(len(pred))
        
        ax5.plot(time_points, pred, 'g-o', linewidth=3, markersize=8, label='Prédiction')
        
        if 'confidence_interval' in latest_prediction:
            ci = latest_prediction['confidence_interval']
            ax5.fill_between(time_points, ci['lower'], ci['upper'], 
                           alpha=0.2, color='green', label='Intervalle de Confiance')
        
        ax5.set_title("Dernière Prédiction", fontsize=14, fontweight='bold')
        ax5.set_xlabel("Jour")
        ax5.set_ylabel("Valeur Prédite")
        ax5.legend()
        ax5.grid(True, alpha=0.3)
    else:
        # Statistiques textuelles
        ax5 = fig.add_subplot(gs[2, :])
        ax5.axis('off')
        
        stats_text = f"""
        RÉSULTATS GLOBAUX
        ════════════════════════════════════════
        Fenêtres traitées: {len(valid_results)}
        
        MAE moyen: {np.mean(mae_scores):.3f} ± {np.std(mae_scores):.3f}
        MAE médian: {np.median(mae_scores):.3f}
        MAE meilleur: {np.min(mae_scores):.3f}
        
        R² moyen: {np.mean(r2_scores):.3f} ± {np.std(r2_scores):.3f}
        R² médian: {np.median(r2_scores):.3f}
        R² meilleur: {np.max(r2_scores):.3f}
        """
        
        ax5.text(0.5, 0.5, stats_text, ha='center', va='center', 
                fontsize=12, fontfamily='monospace',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
    
    return fig