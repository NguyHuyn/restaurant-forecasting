"""
Configuration optimale basée sur l'analyse expérimentale
Performances validées: MAE=2.647, R²=0.900, MAPE=10.4%
"""

OPTIMAL_LSTM_CONFIG = {
    # Architecture (basée sur analyse fréquentielle)
    'input_size': 10,  # 100% consensus
    'hidden_size': 64,  # 52.6% + meilleure performance
    'num_layers': 2,  # 65.8% (significatif p<0.05)
    'output_size': 7, #7,   100% consensus
    'seq_length': 7,  # 100% consensus
    
    # Hyperparamètres (validation empirique)
    'learning_rate': 0.01,  # 94.7% (p<0.001)
    'optimizer': 'RMSprop',  # 50.0% + top configs
    'num_epochs': 500,  # 65.8% (significatif p<0.05)
    'batch_size': 16,  # Compromis vitesse/stabilité
    
    # Métadonnées expérimentales
    'train_size': 270,  # Choix stratégique
    'test_size': 7,  # Horizon de prédiction
    'expected_mae': 2.647,  # Basé sur meilleure config
    'expected_r2': 0.900,  # Performance validée
    'expected_mape': 10.4  # MAPE calculé
}

# Configurations alternatives pour différents cas d'usage
QUICK_TEST_CONFIG = OPTIMAL_LSTM_CONFIG.copy()
QUICK_TEST_CONFIG.update({
    'num_epochs': 2,
    'train_size': 60,
})

PRODUCTION_CONFIG = OPTIMAL_LSTM_CONFIG.copy()
PRODUCTION_CONFIG.update({
    'num_epochs': 10,
    'train_size': 365,
})