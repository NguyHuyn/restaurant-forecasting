"""
Module d'entraînement pour modèles LSTM - Version corrigée multi-output
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from datetime import timedelta
from typing import Dict, Any, List, Optional, Tuple
import time
import warnings

from models.lstm_model import LSTMModel
from data.dataset import TimeseriesDataset
from data.preprocessor import TimeSeriesPreprocessor
from utils.metrics import calculate_metrics
from config.lstm_config import OPTIMAL_LSTM_CONFIG

class LSTMTrainer:
    """
    Trainer pour modèles LSTM avec configuration optimisée - Architecture propre
    Responsabilité unique: ENTRAÎNEMENT seulement
    """
    
    def __init__(self, config: Dict[str, Any] = None, device: str = None):
        """
        Args:
            config: Configuration du modèle (par défaut: OPTIMAL_LSTM_CONFIG)
            device: Device PyTorch ('cpu', 'cuda', ou auto-détection)
        """
        self.config = config or OPTIMAL_LSTM_CONFIG.copy()
        self.device = device or self._get_device()
        self.model = None
        self.preprocessor = None
        self.training_history = []
        
        # Validation de la configuration
        self._validate_config()
        
        print(f"Trainer initialisé avec device: {self.device}")
    
    def _validate_config(self):
        """Valide la configuration"""
        required_keys = ['seq_length', 'hidden_size', 'num_layers', 'learning_rate', 'num_epochs']
        for key in required_keys:
            if key not in self.config:
                raise ValueError(f"Clé manquante dans la configuration: {key}")
        
        # Valeurs par défaut pour les clés optionnelles
        defaults = {
            'input_size': 1,
            'output_size': 1,
            'batch_size': 32,
            'optimizer': 'Adam',
            'test_size': 7,
            'train_size': 90,
            'target_column': 'qty',
            'patience': 10
        }
        
        for key, default_value in defaults.items():
            if key not in self.config:
                self.config[key] = default_value
    
    def _get_device(self) -> str:
        """Auto-détection du device optimal"""
        if torch.cuda.is_available():
            return 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'  # Apple Silicon
        else:
            return 'cpu'
    
    def _get_optimizer(self, model_parameters) -> torch.optim.Optimizer:
        """Crée l'optimiseur selon la configuration"""
        optimizer_map = {
            'Adam': optim.Adam,
            'SGD': optim.SGD,
            'RMSprop': optim.RMSprop,
            'Adagrad': optim.Adagrad,
            'AdamW': optim.AdamW
        }
        
        optimizer_class = optimizer_map.get(self.config['optimizer'], optim.Adam)
        
        # Paramètres supplémentaires selon l'optimiseur
        optimizer_params = {'lr': self.config['learning_rate']}
        if self.config['optimizer'] in ['Adam', 'AdamW']:
            optimizer_params.update({
                'betas': (0.9, 0.999),
                'eps': 1e-8,
                'weight_decay': self.config.get('weight_decay', 1e-5)
            })
        
        return optimizer_class(model_parameters, **optimizer_params)
    
    def _prepare_data_for_training(self, X: np.ndarray, y: np.ndarray, 
                                 feature_names: List[str] = None) -> Tuple[np.ndarray, np.ndarray, TimeSeriesPreprocessor]:
        """
        Prépare les données pour l'entraînement de manière cohérente
        
        Args:
            X: Features (numpy array)
            y: Target (numpy array)
            feature_names: Noms des features (optionnel)
            
        Returns:
            X_scaled, y_scaled, preprocessor
        """
        # Création d'un DataFrame structuré
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(X.shape[1] if X.ndim > 1 else 1)]
        
        # S'assurer que X est 2D
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Création du DataFrame avec structure cohérente
        df = pd.DataFrame(X, columns=feature_names)
        df[self.config['target_column']] = y
        
        # Validation des données
        if df.isnull().any().any():
            warnings.warn("Données manquantes détectées, elles seront interpolées")
            df = df.interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')
        
        # Preprocessing avec configuration explicite
        preprocessor = TimeSeriesPreprocessor(
            scaler_type='minmax',  # ou votre type préféré
            date_column=None,  # Pas de colonne de date dans ce contexte
            target_column=self.config['target_column']
        )
        
        try:
            X_scaled, y_scaled = preprocessor.fit_transform(df)
            
            # Vérification des dimensions après preprocessing
            expected_features = len(feature_names)
            if X_scaled.shape[1] != expected_features:
                raise ValueError(f"Erreur preprocessing: {X_scaled.shape[1]} features != {expected_features} attendues")
                
            # Validation silencieuse des dimensions
            if len(preprocessor.feature_columns) != expected_features:
                raise ValueError(f"Incohérence features: {len(preprocessor.feature_columns)} != {expected_features}")
            
        except Exception as e:
            raise ValueError(f"Erreur lors du preprocessing: {e}")
        
        # Validation des données préprocessées
        if not isinstance(X_scaled, np.ndarray) or not isinstance(y_scaled, np.ndarray):
            raise ValueError("Le preprocessor doit retourner des numpy arrays")
        
        if X_scaled.shape[0] != y_scaled.shape[0]:
            raise ValueError(f"Incohérence après preprocessing: X={X_scaled.shape}, y={y_scaled.shape}")
        
        return X_scaled, y_scaled, preprocessor
    
    def train_single_window(self, X_train: np.ndarray, y_train: np.ndarray, 
                          y_test: np.ndarray, feature_names: List[str] = None, 
                          verbose: bool = True) -> Dict[str, Any]:
        """
        Entraîne le modèle sur une fenêtre de données
        
        Args:
            X_train: Features d'entraînement
            y_train: Target d'entraînement  
            y_test: Target de test (pour évaluation)
            feature_names: Noms des features
            verbose: Affichage des logs
            
        Returns:
            Dictionnaire avec résultats d'entraînement
        """
        # Validation des dimensions
        if len(X_train) != len(y_train):
            raise ValueError(f"X_train et y_train doivent avoir la même longueur: {len(X_train)} vs {len(y_train)}")
        
        # Vérification des données suffisantes
        required_length = self.config['seq_length'] + self.config['test_size']
        if len(X_train) < required_length:
            raise ValueError(f"Données insuffisantes: {len(X_train)} < {required_length}")
        
        # S'assurer que X_train est 2D
        if X_train.ndim == 1:
            X_train = X_train.reshape(-1, 1)
        
        # Ajustement automatique de input_size
        actual_input_size = X_train.shape[1]
        if actual_input_size != self.config['input_size']:
            if verbose:
                print(f"Ajustement input_size: {self.config['input_size']} → {actual_input_size}")
            self.config['input_size'] = actual_input_size
        
        # Préparation des données avec structure cohérente
        try:
            X_scaled, y_scaled, preprocessor = self._prepare_data_for_training(
                X_train, y_train, feature_names
            )
            self.preprocessor = preprocessor
        except Exception as e:
            raise ValueError(f"Erreur lors de la préparation des données: {e}")
        
        # Validation finale des données
        min_samples = self.config['seq_length'] + self.config['output_size']
        if len(X_scaled) < min_samples:
            raise ValueError(f"Pas assez de données après preprocessing: {len(X_scaled)} < {min_samples}")
        
        # Création du dataset et dataloader - CORRECTION PRINCIPALE
        try:
            dataset = TimeseriesDataset(
                X_scaled, y_scaled,
                seq_length=self.config['seq_length'],
                horizon=self.config['output_size']  # 7 pour multi-output
            )
            
            if len(dataset) == 0:
                raise ValueError("Dataset vide après création des séquences")
            
            if verbose:
                print(f"Dataset créé: {len(dataset)} échantillons")
                if len(dataset) > 0:
                    x_sample, y_sample = dataset[0]
                    print(f"Dimensions échantillon: X={x_sample.shape}, y={y_sample.shape}")
                    print(f"Target shape attendue: {self.config['output_size']} jours")
                
            dataloader = DataLoader(
                dataset, 
                batch_size=min(self.config['batch_size'], len(dataset)),
                shuffle=True,
                drop_last=False
            )
        except Exception as e:
            raise ValueError(f"Erreur lors de la création du DataLoader: {e}")
        
        # Initialisation du modèle
        self.model = LSTMModel(
            input_size=self.config['input_size'],
            hidden_size=self.config['hidden_size'],
            num_layers=self.config['num_layers'],
            output_size=self.config['output_size']
        )
        
        self.model.to(self.device)
        
        # Optimiseur et fonction de perte
        optimizer = self._get_optimizer(self.model.parameters())
        criterion = nn.MSELoss()  # MSE pour stabilité numérique
        
        # Entraînement
        start_time = time.time()
        self.model.train()
        
        epoch_losses = []
        best_loss = float('inf')
        patience_counter = 0
        patience = self.config.get('patience', 10)
        
        if verbose:
            print(f"Début entraînement: {len(dataset)} échantillons, {len(dataloader)} batches")
        
        for epoch in range(self.config['num_epochs']):
            epoch_loss = 0.0
            batch_count = 0
            
            for x_batch, y_batch in dataloader:
                try:
                    x_batch = x_batch.to(self.device).float()  # Shape: (batch, seq_length, features)
                    y_batch = y_batch.to(self.device).float()  # Shape: (batch, 7)
                    
                    # Vérification des dimensions
                    if x_batch.size(0) == 0:
                        continue
                    
                    # Forward pass
                    self.model.zero_grad()
                    output = self.model(x_batch)  # Shape: (batch, 7)
                    
                    # CORRECTION: Pas de reshape pour multi-output
                    # Suppression des lignes problématiques de reshape
                    loss = criterion(output, y_batch)
                    
                    # Vérification de la validité du loss
                    if torch.isnan(loss) or torch.isinf(loss):
                        continue
                    
                    # Backward pass
                    loss.backward()
                    
                    # Gradient clipping pour stabilité
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    batch_count += 1
                    
                except Exception as e:
                    if verbose:
                        print(f"Erreur dans le batch {batch_count+1}: {e}")
                    continue
            
            if batch_count == 0:
                if verbose:
                    print("Aucun batch valide dans cette époque")
                break
            
            avg_epoch_loss = epoch_loss / batch_count
            epoch_losses.append(avg_epoch_loss)
            
            if verbose and (epoch + 1) % max(1, self.config['num_epochs'] // 10) == 0:
                print(f"Époque {epoch+1}/{self.config['num_epochs']}, Loss: {avg_epoch_loss:.6f}")
            
            # Early stopping amélioré
            if avg_epoch_loss < best_loss * 0.999:  # Amélioration significative
                best_loss = avg_epoch_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience and epoch > self.config['num_epochs'] // 4:
                    if verbose:
                        print(f"Early stopping à l'époque {epoch+1} (patience={patience})")
                    break
        
        training_time = time.time() - start_time
        
        # Évaluation finale avec gestion d'erreur robuste
        predictions = self._make_predictions_safe(X_scaled, y_train, preprocessor, verbose)
        
        if predictions is None or len(predictions) != len(y_test):
            # Fallback: prédiction simple basée sur la dernière valeur
            predictions = np.full(len(y_test), y_train[-1]) if len(y_train) > 0 else np.zeros(len(y_test))
            if verbose:
                print("Utilisation de prédictions de fallback")
        
        # Calcul des métriques
        try:
            metrics = calculate_metrics(y_test, predictions)
        except Exception as e:
            if verbose:
                print(f"Erreur calcul métriques: {e}")
            metrics = {'mae': np.inf, 'rmse': np.inf, 'mape': np.inf, 'r2': -np.inf}
        
        # Nettoyage mémoire
        if self.device == 'cuda':
            torch.cuda.empty_cache()
        
        # Résultats
        result = {
            'predictions': predictions,
            'actuals': y_test,
            'metrics': metrics,
            'training_time': training_time,
            'epochs_completed': len(epoch_losses),
            'final_loss': epoch_losses[-1] if epoch_losses else None,
            'best_loss': best_loss,
            'model': self.model,
            'preprocessor': preprocessor,
            'config_used': self.config.copy(),
            'training_successful': len(epoch_losses) > 0 and best_loss < np.inf
        }
        
        self.training_history.append(result)
        
        if verbose:
            success_msg = "✓" if result['training_successful'] else "✗"
            print(f"{success_msg} Performance: MAE={metrics['mae']:.3f}, R²={metrics.get('r2', -999):.3f}, "
                  f"Temps: {training_time:.1f}s")
        
        return result
    
    def _make_predictions_safe(self, X_scaled: np.ndarray, y_train: np.ndarray, 
                              preprocessor: TimeSeriesPreprocessor, verbose: bool = False) -> Optional[np.ndarray]:
        """Version sécurisée de la prédiction qui évite les problèmes de scaler"""
        try:
            # Première tentative : méthode normale
            predictions = self._make_predictions(X_scaled, preprocessor, verbose)
            if predictions is not None and len(predictions) == self.config['test_size']:
                return predictions
                
            if verbose:
                print("Méthode normale échouée, tentative avec fallback...")
                
        except Exception as e:
            if verbose:
                print(f"Erreur prédiction normale: {e}")
        
        # Fallback : prédiction sans inverse_transform
        return self._make_predictions_fallback(X_scaled, y_train, verbose)
    
    def _make_predictions(self, X_scaled: np.ndarray, preprocessor: TimeSeriesPreprocessor, verbose: bool = False) -> Optional[np.ndarray]:
        """Version multi-output corrigée"""
        try:
            self.model.eval()
            with torch.no_grad():
                seq_length = self.config['seq_length']
                
                if len(X_scaled) < seq_length:
                    return None
                
                # Prendre la dernière séquence
                last_sequence = X_scaled[-seq_length:]
                
                # Prédiction multi-output (7 jours d'un coup)
                x_tensor = torch.tensor(last_sequence, dtype=torch.float32).unsqueeze(0).to(self.device)
                predictions_scaled = self.model(x_tensor).cpu().numpy().flatten()  # Shape: (7,)
                
                # Dénormalisation
                predictions = preprocessor.inverse_transform_target(predictions_scaled)
                
                return predictions
                
        except Exception as e:
            if verbose:
                print(f"Erreur prédiction: {e}")
            return None
    
    def _make_predictions_fallback(self, X_scaled: np.ndarray, y_train: np.ndarray, 
                                  verbose: bool = False) -> Optional[np.ndarray]:
        """Prédiction de fallback pour multi-output"""
        try:
            self.model.eval()
            with torch.no_grad():
                seq_length = self.config['seq_length']
                test_size = self.config['test_size']  # 7
                
                if len(X_scaled) < seq_length:
                    # Fallback simple basé sur la tendance
                    if len(y_train) >= 2:
                        trend = y_train[-1] - y_train[-2]
                        return np.array([y_train[-1] + trend * (i+1) for i in range(test_size)])
                    else:
                        return np.full(test_size, y_train[-1] if len(y_train) > 0 else 0.0)
                
                # Une seule prédiction multi-output
                start_idx = max(0, len(X_scaled) - seq_length)
                x_seq = X_scaled[start_idx:start_idx + seq_length]
                
                if len(x_seq) < seq_length:
                    padding_needed = seq_length - len(x_seq)
                    if len(X_scaled) > 0:
                        padding = np.tile(X_scaled[0], (padding_needed, 1))
                        x_seq = np.vstack([padding, x_seq])
                    else:
                        return np.full(test_size, y_train[-1] if len(y_train) > 0 else 0.0)
                
                # Prédiction multi-output (1 seule passe pour 7 jours)
                x_tensor = torch.tensor(x_seq, dtype=torch.float32).unsqueeze(0).to(self.device)
                predictions_scaled = self.model(x_tensor).cpu().numpy().flatten()  # Shape: (7,)
                
                # Dénormalisation manuelle (approximation)
                y_min, y_max = np.min(y_train), np.max(y_train)
                y_range = y_max - y_min if y_max != y_min else 1.0
                
                predictions = []
                for pred_scaled in predictions_scaled:
                    # Dénormalisation: value = min + scaled * (max - min)
                    pred_value = y_min + pred_scaled * y_range
                    
                    if np.isnan(pred_value) or np.isinf(pred_value):
                        pred_value = y_train[-1] if len(y_train) > 0 else 0.0
                    
                    predictions.append(pred_value)
                
                return np.array(predictions)
                
        except Exception as e:
            if verbose:
                print(f"Erreur prédiction fallback: {e}")
            
            # Dernier recours
            last_value = y_train[-1] if len(y_train) > 0 else 0.0
            return np.full(self.config['test_size'], last_value)
    
    def train_from_dataframe(self, df: pd.DataFrame, target_column: str = None, 
                           date_column: str = 'create_date', verbose: bool = True) -> List[Dict[str, Any]]:
        """
        Entraîne sur plusieurs fenêtres glissantes à partir d'un DataFrame
        
        Args:
            df: DataFrame avec les données
            target_column: Nom de la colonne cible (None = utilise config)
            date_column: Nom de la colonne de dates
            verbose: Affichage des logs
            
        Returns:
            Liste des résultats pour chaque fenêtre
        """
        if target_column is not None:
            self.config['target_column'] = target_column
        
        target_col = self.config['target_column']
        
        # Validation du DataFrame
        if df.empty:
            raise ValueError("DataFrame vide")
        
        if target_col not in df.columns:
            raise ValueError(f"Colonne cible '{target_col}' introuvable")
        
        # Préparation du DataFrame
        df_clean = df.copy()
        
        if date_column in df_clean.columns:
            if df_clean[date_column].dtype == 'object':
                df_clean[date_column] = pd.to_datetime(df_clean[date_column])
            df_clean = df_clean.sort_values(date_column)
        else:
            if verbose:
                print(f"Colonne de date '{date_column}' introuvable, utilisation de l'ordre des lignes")
        
        # Paramètres de fenêtrage
        train_size = self.config['train_size']
        test_size = self.config['test_size']
        
        if len(df_clean) < train_size + test_size:
            raise ValueError(f"Données insuffisantes: {len(df_clean)} < {train_size + test_size}")
        
        if date_column in df_clean.columns:
            initial_day = df_clean[date_column].min()
            last_day = df_clean[date_column].max()
            
            if verbose:
                print(f"Entraînement sur fenêtres: train_size={train_size}, test_size={test_size}")
                print(f"Période: {initial_day.date()} à {last_day.date()}")
        
        # Préparation des features
        exclude_cols = [date_column, target_col] if date_column in df_clean.columns else [target_col]
        feature_cols = [col for col in df_clean.columns if col not in exclude_cols]
        feature_names = feature_cols
        
        if verbose:
            print(f"Features utilisées: {feature_names}")
        
        # Entraînement par fenêtres glissantes
        results = []
        window_count = 0
        
        if date_column in df_clean.columns:
            # Fenêtrage basé sur les dates
            current_day = initial_day
            
            while current_day + timedelta(train_size + test_size - 1) <= last_day:
                start_date = current_day
                end_date = current_day + timedelta(train_size + test_size - 1)
                
                if verbose:
                    print(f"\n--- Fenêtre {window_count+1} ({start_date.date()}) ---")
                
                # Extraction de la fenêtre
                window_data = df_clean[
                    (df_clean[date_column] >= start_date) & 
                    (df_clean[date_column] <= end_date)
                ].copy()
                
                if len(window_data) < train_size + test_size:
                    if verbose:
                        print(f"Fenêtre ignorée: données insuffisantes ({len(window_data)})")
                    current_day += timedelta(1)
                    continue
                
                # Prendre exactement train_size + test_size échantillons
                window_data = window_data.head(train_size + test_size)
                
                result = self._train_window_data(window_data, feature_names, start_date.strftime('%Y-%m-%d'), 
                                               window_count + 1, verbose)
                results.append(result)
                
                current_day += timedelta(1)
                window_count += 1
                
        else:
            # Fenêtrage basé sur l'index
            total_samples = len(df_clean)
            max_start = total_samples - train_size - test_size + 1
            
            for start_idx in range(0, max_start, 7):  # Fenêtre glissante chaque 7 observations
                if verbose:
                    print(f"\n--- Fenêtre {window_count+1} (ligne {start_idx}) ---")
                
                end_idx = start_idx + train_size + test_size
                window_data = df_clean.iloc[start_idx:end_idx].copy()
                
                result = self._train_window_data(window_data, feature_names, f"idx_{start_idx}", 
                                               window_count + 1, verbose)
                results.append(result)
                
                window_count += 1
        
        # Statistiques globales
        if verbose and results:
            self._print_global_stats(results)
        
        return results
    
    def _train_window_data(self, window_data: pd.DataFrame, feature_names: List[str], 
                          start_label: str, window_number: int, verbose: bool) -> Dict[str, Any]:
        """Entraîne sur une fenêtre de données"""
        target_col = self.config['target_column']
        train_size = self.config['train_size']
        test_size = self.config['test_size']
        
        try:
            # Préparation des données
            X = window_data[feature_names].values
            y = window_data[target_col].values
            
            X_train = X[:train_size]
            y_train = y[:train_size]
            y_test = y[train_size:train_size + test_size]
            
            # Validation
            if len(y_test) != test_size:
                y_test = y[-test_size:]  # Prendre les dernières valeurs
            
            # Entraînement sur cette fenêtre
            result = self.train_single_window(X_train, y_train, y_test, feature_names, verbose=False)
            result['start_date'] = start_label
            result['window_number'] = window_number
            
            if verbose:
                metrics = result['metrics']
                success = "✓" if result.get('training_successful', False) else "✗"
                print(f"{success} MAE: {metrics['mae']:.3f}, R²: {metrics.get('r2', -999):.3f}")
            
            return result
            
        except Exception as e:
            if verbose:
                print(f"✗ Erreur: {e}")
            return {
                'start_date': start_label,
                'window_number': window_number,
                'error': str(e),
                'training_successful': False
            }
    
    def _print_global_stats(self, results: List[Dict[str, Any]]):
        """Affiche les statistiques globales"""
        valid_results = [r for r in results if 'metrics' in r and r.get('training_successful', False)]
        
        if valid_results:
            maes = [r['metrics']['mae'] for r in valid_results if r['metrics']['mae'] != np.inf]
            r2s = [r['metrics'].get('r2', -999) for r in valid_results if r['metrics'].get('r2', -999) != -999]
            
            print(f"\n=== RÉSULTATS GLOBAUX ===")
            print(f"Fenêtres traitées: {len(valid_results)}/{len(results)}")
            
            if maes:
                print(f"MAE - Moyenne: {np.mean(maes):.3f}, Médiane: {np.median(maes):.3f}, "
                      f"Min: {np.min(maes):.3f}, Max: {np.max(maes):.3f}")
            
            if r2s:
                print(f"R² - Moyenne: {np.mean(r2s):.3f}, Médiane: {np.median(r2s):.3f}")
            
            avg_time = np.mean([r['training_time'] for r in valid_results])
            print(f"Temps moyen par fenêtre: {avg_time:.1f}s")
        else:
            print(f"\n=== AUCUN RÉSULTAT VALIDE ===")
            print(f"Fenêtres échouées: {len(results)}")
    
    def get_trained_predictor(self):
        """
        NOUVELLE MÉTHODE: Retourne un LSTMPredictor entraîné
        Architecture propre: le Trainer créé le Predictor
        """
        from prediction.predictor import LSTMPredictor  # Import local pour éviter la circularité
        
        if not self.training_history:
            raise ValueError("Aucun entraînement effectué")
        
        # Créer un predictor avec la même config
        predictor = LSTMPredictor(self.config)
        
        # Transférer les résultats d'entraînement
        predictor.last_training_results = self.training_history
        predictor.is_trained = len([r for r in self.training_history if 'metrics' in r]) > 0
        
        # Sauvegarder les colonnes features utilisées si disponibles
        valid_results = [r for r in self.training_history if 'preprocessor' in r]
        if valid_results:
            preprocessor = valid_results[-1]['preprocessor']
            predictor.feature_columns = preprocessor.feature_columns
        
        return predictor
    
    def save_model(self, filepath: str, include_preprocessor: bool = True):
        """Sauvegarde le modèle et sa configuration"""
        if self.model is None:
            raise ValueError("Aucun modèle à sauvegarder")
        
        save_dict = {
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'model_architecture': {
                'input_size': self.config['input_size'],
                'hidden_size': self.config['hidden_size'],
                'num_layers': self.config['num_layers'],
                'output_size': self.config['output_size']
            },
            'training_history_summary': {
                'num_trainings': len(self.training_history),
                'last_training_success': self.training_history[-1].get('training_successful', False) if self.training_history else False
            }
        }
        
        if include_preprocessor and self.preprocessor is not None:
            save_dict['preprocessor'] = self.preprocessor
        
        torch.save(save_dict, filepath)
        print(f"Modèle sauvegardé: {filepath}")
    
    def load_model(self, filepath: str) -> Dict[str, Any]:
        """Charge un modèle sauvegardé"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.config.update(checkpoint['config'])
        
        # Recréation du modèle avec l'architecture sauvegardée
        arch = checkpoint.get('model_architecture', self.config)
        self.model = LSTMModel(
            input_size=arch['input_size'],
            hidden_size=arch['hidden_size'],
            num_layers=arch['num_layers'],
            output_size=arch['output_size']
        )
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        
        if 'preprocessor' in checkpoint:
            self.preprocessor = checkpoint['preprocessor']
        
        info = checkpoint.get('training_history_summary', {})
        print(f"Modèle chargé: {filepath}")
        return info