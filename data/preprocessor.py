"""
Préprocesseur de données pour séries temporelles
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from typing import Tuple, Optional, Dict, Any
import warnings

class TimeSeriesPreprocessor:
    """
    Préprocesseur spécialisé pour les séries temporelles
    """
    
    def __init__(self, scaler_type='minmax', date_column='create_date', target_column='qty'):
        """
        Args:
            scaler_type: Type de normalisation ('minmax', 'standard', 'robust')
            date_column: Nom de la colonne de dates
            target_column: Nom de la colonne cible
        """
        self.date_column = date_column
        self.target_column = target_column
        self.scaler_x = None
        self.scaler_y = None
        self.feature_columns = None
        
        # Sélection du scaler - CRÉER DES INSTANCES SÉPARÉES
        scaler_classes = {
            'minmax': MinMaxScaler,
            'standard': StandardScaler,
            'robust': RobustScaler
        }
        
        if scaler_type not in scaler_classes:
            raise ValueError(f"scaler_type doit être dans {list(scaler_classes.keys())}")
        
        # CORRECTION: Créer des instances séparées
        self.scaler_x = scaler_classes[scaler_type]()  # Pour les features (X)
        self.scaler_y = scaler_classes[scaler_type]()  # Pour la target (y)
    
    def validate_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validation et nettoyage du DataFrame"""
        if df.empty:
            raise ValueError("Le DataFrame est vide")
        
        # Conversion des dates
        if self.date_column in df.columns:
            if df[self.date_column].dtype == object:
                df[self.date_column] = pd.to_datetime(df[self.date_column])
        else:
            warnings.warn(f"Colonne {self.date_column} introuvable")
        
        # Vérification de la cible
        if self.target_column not in df.columns:
            raise ValueError(f"Colonne cible {self.target_column} introuvable")
        
        # Suppression des valeurs manquantes
        initial_len = len(df)
        df = df.dropna()
        if len(df) != initial_len:
            warnings.warn(f"Suppression de {initial_len - len(df)} lignes avec valeurs manquantes")
        
        return df.sort_values(self.date_column) if self.date_column in df.columns else df
    
    def prepare_features_target(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sépare les features et la cible
        
        Returns:
            X: Features array
            y: Target array
        """
        # Colonnes à exclure des features
        exclude_cols = [self.date_column, self.target_column]
        self.feature_columns = [col for col in df.columns if col not in exclude_cols]
        
        if not self.feature_columns:
            raise ValueError("Aucune feature trouvée après exclusion des colonnes")
        
        X = df[self.feature_columns].values
        y = df[self.target_column].values
        
        return X, y
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit et transform les données
        
        Returns:
            X_scaled: Features normalisées
            y_scaled: Target normalisée
        """
        df_clean = self.validate_dataframe(df)
        X, y = self.prepare_features_target(df_clean)
        
        # Normalisation des features
        X_scaled = self.scaler_x.fit_transform(X)
        
        # Normalisation de la cible (reshape pour sklearn)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).reshape(-1)
        
        return X_scaled, y_scaled
    
    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transform des nouvelles données (scalers déjà fittés)
        """
        if self.scaler_x is None or self.scaler_y is None:
            raise ValueError("Scalers non initialisés. Utilisez fit_transform d'abord.")
        
        df_clean = self.validate_dataframe(df)
        X, y = self.prepare_features_target(df_clean)
        
        X_scaled = self.scaler_x.transform(X)
        y_scaled = self.scaler_y.transform(y.reshape(-1, 1)).reshape(-1)
        
        return X_scaled, y_scaled
    
    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """Inverse la normalisation de la cible"""
        if self.scaler_y is None:
            raise ValueError("Scaler target non initialisé")
        
        return self.scaler_y.inverse_transform(y_scaled.reshape(-1, 1)).reshape(-1)
    
    def get_preprocessing_info(self) -> Dict[str, Any]:
        """Informations sur le préprocessing"""
        return {
            'feature_columns': self.feature_columns,
            'n_features': len(self.feature_columns) if self.feature_columns else 0,
            'scaler_type': type(self.scaler_x).__name__,
            'date_column': self.date_column,
            'target_column': self.target_column
        }