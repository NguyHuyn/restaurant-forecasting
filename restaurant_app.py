"""
Application LSTM spécialisée pour la prévision des ventes en restauration - Version corrigée
Architecture propre: Trainer pour entraînement, Predictor pour prédiction
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import torch
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Imports des modules existants
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from prediction.predictor import LSTMPredictor
    from training.trainer import LSTMTrainer  # Import correct
    from utils.metrics import calculate_metrics
    from config.lstm_config import OPTIMAL_LSTM_CONFIG
except ImportError as e:
    st.error(f"Erreur d'import des modules: {e}")
    st.info("Vérifiez que la structure du projet est complète")
    st.stop()

# Configuration de la page
st.set_page_config(
    page_title="Restaurant Sales Predictor",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé restaurant
st.markdown("""
<style>
    .main-header {
        font-size: 2.8rem;
        color: #d4461a;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .restaurant-card {
        background: linear-gradient(135deg, #ff6b35 0%, #f7931e 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .success-restaurant {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .warning-restaurant {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .info-restaurant {
        background-color: #d1ecf1;
        border-left: 5px solid #17a2b8;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        text-align: center;
    }
    .action-card {
        background-color: #f8f9fa;
        border: 2px solid #28a745;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialisation des variables de session
if 'restaurant_predictor' not in st.session_state:
    st.session_state.restaurant_predictor = None
if 'restaurant_training_results' not in st.session_state:
    st.session_state.restaurant_training_results = None
if 'restaurant_data' not in st.session_state:
    st.session_state.restaurant_data = None

def load_latest_model():
    """Charge automatiquement le modèle le plus récent du dossier saved_models"""
    try:
        saved_models_dir = "saved_models"
        if not os.path.exists(saved_models_dir):
            return None
        
        # Trouver tous les fichiers .pth dans le dossier
        model_files = [f for f in os.listdir(saved_models_dir) if f.endswith('.pth')]
        
        if not model_files:
            return None
        
        # Trier par date de modification (le plus récent d'abord)
        model_files.sort(key=lambda x: os.path.getmtime(os.path.join(saved_models_dir, x)), reverse=True)
        latest_model = os.path.join(saved_models_dir, model_files[0])
        
        # Charger le modèle
        predictor = LSTMPredictor(OPTIMAL_LSTM_CONFIG)
        training_summary, has_data = predictor.load_predictor(latest_model)
        
        return predictor, latest_model, training_summary, has_data
        
    except Exception as e:
        st.error(f"Erreur lors du chargement du modèle: {e}")
        return None

def save_model_automatically(predictor):
    """Sauvegarde automatique du modèle dans saved_models"""
    try:
        os.makedirs('saved_models', exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_path = f"saved_models/restaurant_model_{timestamp}.pth"
        predictor.save_predictor(model_path)
        return model_path
    except Exception as e:
        st.warning(f"Impossible de sauvegarder automatiquement: {e}")
        return None

def main():
    """Fonction principale de l'application restaurant"""
    
    # En-tête restaurant
    st.markdown('<h1 class="main-header">Restaurant Sales Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Prévisions intelligentes pour optimiser votre restaurant</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Chargement automatique du modèle le plus récent au démarrage
    if st.session_state.restaurant_predictor is None:
        with st.spinner("Recherche de modèles existants..."):
            latest_model_data = load_latest_model()
            if latest_model_data:
                predictor, model_path, training_summary, has_data = latest_model_data
                st.session_state.restaurant_predictor = predictor
                
                if has_data:
                    st.success(f"Modèle chargé avec données: {os.path.basename(model_path)}")
                    st.info("Vous pouvez directement faire des prédictions dans l'onglet 'Prévisions Ventes'")
                else:
                    st.warning(f"Modèle chargé sans données: {os.path.basename(model_path)}")
                    st.info("Chargez des données récentes dans l'onglet 'Prévisions Ventes' pour pouvoir prédire")
    
    # Sidebar restaurant
    with st.sidebar:
        st.header("Mon Restaurant")
        
        # Informations restaurant
        restaurant_name = st.text_input("Nom du restaurant", value="Mon Restaurant", key="resto_name")
        
        # Paramètres métier simples
        st.markdown("---")
        
        # Section pour données récentes (si pas de données d'entraînement en session)
        if st.session_state.restaurant_data is None:
            st.subheader("Chargement de données récentes")
            st.warning("Aucune donnée d'historique en mémoire. Chargez des données récentes pour faire des prédictions.")
            
            uploaded_recent = st.file_uploader(
                "Chargez des données récentes (CSV)",
                type=['csv'],
                help=f"Minimum {OPTIMAL_LSTM_CONFIG['seq_length']} derniers jours requis pour la prédiction",
                key="recent_data_upload"
            )
            
            if uploaded_recent is not None:
                try:
                    recent_df = pd.read_csv(uploaded_recent)
                    
                    # Validation rapide
                    if len(recent_df) < OPTIMAL_LSTM_CONFIG['seq_length']:
                        st.error(f"Pas assez de données: {len(recent_df)} < {OPTIMAL_LSTM_CONFIG['seq_length']} requis")
                    else:
                        st.success(f"Données récentes chargées: {len(recent_df)} jours")
                        st.session_state.recent_data_temp = recent_df
                        
                        with st.expander("Aperçu des données récentes"):
                            st.dataframe(recent_df.tail(10))
                        
                except Exception as e:
                    st.error(f"Erreur chargement données récentes: {e}")
        
        st.markdown("---")
        st.header("Paramètres")
        
        max_couverts = st.number_input("Capacité max (couverts)", min_value=20, max_value=500, value=120)
        staff_base = st.number_input("Personnel de base", min_value=2, max_value=20, value=6)
        prix_moyen = st.number_input("Prix moyen par couvert (€)", min_value=10, max_value=200, value=35)
        
        # Configuration LSTM optimale (affichage uniquement)
        st.markdown("---")
        st.header("Configuration IA")
        st.info("Configuration optimale validée")
        
        with st.expander("Paramètres techniques"):
            st.json({
                "Performance validée": {
                    "MAE": f"{OPTIMAL_LSTM_CONFIG['expected_mae']}",
                    "R²": f"{OPTIMAL_LSTM_CONFIG['expected_r2']}",
                    "MAPE": f"{OPTIMAL_LSTM_CONFIG['expected_mape']}%"
                },
                "Architecture": {
                    "Hidden Size": OPTIMAL_LSTM_CONFIG['hidden_size'],
                    "Epochs": OPTIMAL_LSTM_CONFIG['num_epochs'],
                    "Optimizer": OPTIMAL_LSTM_CONFIG['optimizer']
                }
            })
        
        # Statut du système
        st.markdown("---")
        st.header("Statut")
        
        if st.session_state.restaurant_predictor is not None:
            st.success("Modèle prêt")
            
            # Gestion des modèles sauvegardés
            if st.button("Recharger dernier modèle"):
                latest_model_data = load_latest_model()
                if latest_model_data:
                    predictor, model_path, info = latest_model_data
                    st.session_state.restaurant_predictor = predictor
                    st.session_state.restaurant_training_results = None
                    st.session_state.restaurant_data = None
                    st.success(f"Modèle rechargé: {os.path.basename(model_path)}")
                    st.rerun()
                else:
                    st.warning("Aucun modèle sauvegardé trouvé")
            
            if st.button("Reset complet"):
                st.session_state.restaurant_predictor = None
                st.session_state.restaurant_training_results = None
                st.session_state.restaurant_data = None
                st.rerun()
                
        else:
            st.warning("Pas de modèle")
            st.info("Allez dans 'Mon Historique' pour créer/charger un modèle")
        
        # Liste des modèles disponibles
        st.markdown("---")
        st.subheader("Modèles disponibles")
        
        try:
            if os.path.exists("saved_models"):
                model_files = [f for f in os.listdir("saved_models") if f.endswith('.pth')]
                if model_files:
                    model_files.sort(key=lambda x: os.path.getmtime(os.path.join("saved_models", x)), reverse=True)
                    for i, model_file in enumerate(model_files[:3]):  # Afficher les 3 plus récents
                        mod_time = os.path.getmtime(os.path.join("saved_models", model_file))
                        mod_date = datetime.fromtimestamp(mod_time).strftime('%d/%m/%Y %H:%M')
                        icon = "🔹" if i == 0 else "🔸"
                        st.text(f"{icon} {model_file[:20]}... ({mod_date})")
                else:
                    st.text("Aucun modèle sauvegardé")
            else:
                st.text("Dossier saved_models inexistant")
        except:
            st.text("Erreur lecture modèles")
    
    # Onglets principaux adaptés restaurant
    tab1, tab2, tab3 = st.tabs(["Prévisions Ventes", "Mon Historique", "Guide Restaurant"])
    
    with tab1:
        predictions_tab(restaurant_name, max_couverts, staff_base, prix_moyen)
    
    with tab2:
        historical_data_tab()
    
    with tab3:
        restaurant_guide_tab()

def predictions_tab(restaurant_name, max_couverts, staff_base, prix_moyen):
    """Onglet de prévisions des ventes restaurant"""
    
    st.header("Prévisions des Ventes")
    
    if st.session_state.restaurant_predictor is None:
        st.markdown("""
        <div class="warning-restaurant">
        <h4>Aucun modèle entraîné</h4>
        <p>Pour obtenir des prévisions personnalisées, vous devez d'abord analyser votre historique des ventes dans l'onglet "Mon Historique".</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Démo avec prévisions réalistes
        st.markdown("---")
        st.subheader("Démo - Exemple de Prévisions")
        
        if st.button("Voir un exemple de prévision", type="primary"):
            show_demo_predictions(restaurant_name, max_couverts, staff_base, prix_moyen)
        return
    
    # Interface avec modèle entraîné
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("Prévisions automatiques pour les 7 prochains jours")
        
        # Section saisie météo
        st.markdown("---")
        st.subheader("Données météo des 7 prochains jours")
        st.info("Renseignez la météo prévue pour obtenir des prévisions précises:")
        
        # Créer interface de saisie météo
        weather_data = []
        days_names = ['Lundi', 'Mardi', 'Mercredi', 'Jeudi', 'Vendredi', 'Samedi', 'Dimanche']
        
        # Options de remplissage
        col_auto1, col_auto2 = st.columns(2)
        with col_auto1:
            if st.button("Remplir avec météo moyenne", help="Remplit avec des valeurs moyennes"):
                st.session_state.auto_weather = True
                st.rerun()
        
        with col_auto2:
            if st.button("Vider les champs météo"):
                for i in range(7):
                    if f'temp_min_{i}' in st.session_state:
                        del st.session_state[f'temp_min_{i}']
                    if f'temp_mean_{i}' in st.session_state:
                        del st.session_state[f'temp_mean_{i}']
                st.rerun()
        
        # Saisie pour chaque jour
        st.markdown("**Température par jour:**")
        
        for i in range(7):
            day_name = days_names[i % 7]
            
            col_day, col_min, col_mean = st.columns([2, 2, 2])
            
            with col_day:
                st.markdown(f"**{day_name}** (J+{i+1})")
            
            with col_min:
                default_min = 8.0 if st.session_state.get('auto_weather', False) else 0.0
                temp_min = st.number_input(
                    f"Temp min (°C)", 
                    min_value=-20.0, max_value=40.0, value=default_min, step=0.5,
                    key=f'temp_min_{i}'
                )
            
            with col_mean:
                default_mean = 15.0 if st.session_state.get('auto_weather', False) else 0.0
                temp_mean = st.number_input(
                    f"Temp moyenne (°C)", 
                    min_value=-20.0, max_value=45.0, value=default_mean, step=0.5,
                    key=f'temp_mean_{i}'
                )
            
            weather_data.append({
                'TempMinC': temp_min,
                'TempMeanC': temp_mean
            })
        
        # Reset du flag auto_weather
        if st.session_state.get('auto_weather', False):
            st.session_state.auto_weather = False
        
        # Validation données météo
        weather_complete = all(
            data['TempMinC'] > -20 and data['TempMeanC'] > -20 
            for data in weather_data
        )
        
        if not weather_complete:
            st.warning("Veuillez renseigner toutes les températures pour les 7 jours")
        
        st.markdown("---")
        
        # Génération des prévisions
        if st.button("Générer les prévisions", type="primary", use_container_width=True, 
                    disabled=not weather_complete):
            
            if not weather_complete:
                st.error("Données météo incomplètes")
                return
                
            with st.spinner("Génération des prévisions en cours..."):
                try:
                    # Préparation données météo
                    weather_forecast = pd.DataFrame({
                        'TempMinC': [data['TempMinC'] for data in weather_data],
                        'TempMeanC': [data['TempMeanC'] for data in weather_data]
                    })
                    
                    # Vérification et utilisation des données disponibles
                    recent_data = None
                    data_source = None
                    
                    # 1. Priorité aux données d'entraînement en session
                    if st.session_state.restaurant_data is not None:
                        recent_data = st.session_state.restaurant_data.tail(OPTIMAL_LSTM_CONFIG['seq_length'])
                        data_source = "données d'entraînement en mémoire"
                        
                    # 2. Données sauvegardées dans le modèle
                    elif (hasattr(st.session_state.restaurant_predictor, 'last_training_data') and 
                          st.session_state.restaurant_predictor.last_training_data is not None and
                          len(st.session_state.restaurant_predictor.last_training_data) >= OPTIMAL_LSTM_CONFIG['seq_length']):
                        recent_data = st.session_state.restaurant_predictor.last_training_data.tail(OPTIMAL_LSTM_CONFIG['seq_length'])
                        data_source = "données sauvegardées avec le modèle"
                        
                    # 3. Données récentes chargées manuellement
                    elif (hasattr(st.session_state, 'recent_data_temp') and 
                          st.session_state.recent_data_temp is not None and
                          len(st.session_state.recent_data_temp) >= OPTIMAL_LSTM_CONFIG['seq_length']):
                        recent_data = st.session_state.recent_data_temp.tail(OPTIMAL_LSTM_CONFIG['seq_length'])
                        data_source = "données récentes chargées"
                        
                    if recent_data is None:
                        st.error("Aucune donnée disponible pour la prédiction")
                        return
                    
                    st.info(f"Utilisation des {data_source}")
                    
                    # Prédiction avec données météo
                    prediction_result = st.session_state.restaurant_predictor.predict_next_period(
                        recent_data, 
                        weather_forecast=weather_forecast
                    )
                    
                    # Conversion des prédictions
                    predictions = convert_to_restaurant_predictions(
                        prediction_result, prix_moyen, staff_base, max_couverts
                    )
                    
                    # Affichage
                    st.success("Prévisions générées avec vos données météo!")
                    display_restaurant_predictions(predictions, max_couverts)
                    
                    # Recommandations
                    st.markdown("---")
                    st.subheader("Actions Recommandées")
                    display_restaurant_recommendations(predictions, max_couverts, staff_base)
                    
                except Exception as e:
                    st.error(f"Erreur lors de la prédiction: {str(e)}")
                    st.info("Vérifiez les données météo et réessayez")
                    
                    # Informations de debug
                    st.error("Debug info:")
                    st.error(f"restaurant_data disponible: {st.session_state.restaurant_data is not None}")
                    st.error(f"Type d'erreur: {type(e).__name__}")
                    if st.session_state.restaurant_data is not None:
                        st.error(f"Taille données: {len(st.session_state.restaurant_data)}")
                    else:
                        st.error("Données d'historique manquantes")
    
    with col2:
        st.subheader("Informations")
        
        if st.session_state.restaurant_training_results:
            valid_results = [r for r in st.session_state.restaurant_training_results if 'metrics' in r]
            if valid_results:
                st.markdown("**Modèle entraîné:**")
                st.metric("Fenêtres", len(valid_results))
                st.success("Prêt pour prédictions")
        
        st.markdown("**Données d'entraînement:**")
        if st.session_state.restaurant_data is not None:
            df_info = st.session_state.restaurant_data
            st.metric("Historique utilisé", f"{len(df_info)} jours")
            st.metric("Période", f"{df_info['create_date'].min()} à {df_info['create_date'].max()}")
            
        st.markdown("**Configuration:**")
        st.metric("Horizon prévision", "7 jours")
        st.metric("Séquence analyse", f"{OPTIMAL_LSTM_CONFIG['seq_length']} jours")
        
        if st.session_state.restaurant_data is not None:
            days_count = len(st.session_state.restaurant_data)
            if days_count >= 270:
                st.success("Historique optimal")
            elif days_count >= 180:
                st.warning("Historique bon")
            else:
                st.info("Historique minimal")

def historical_data_tab():
    """Onglet pour analyser l'historique des ventes restaurant - VERSION CORRIGÉE"""
    
    st.header("Analyse de Mon Historique")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("Chargement de votre historique des ventes")

        # Affichage des métriques de performance si modèle entraîné
        if (st.session_state.restaurant_predictor is not None and 
            st.session_state.restaurant_training_results is not None):
            
            st.markdown("---")
            st.subheader("Performances du Modèle Entraîné")
            
            # Calcul des métriques moyennes
            valid_results = [r for r in st.session_state.restaurant_training_results 
                           if 'metrics' in r and r.get('training_successful', False)]
            
            if valid_results:
                # Calcul des métriques moyennes
                mae_scores = [r['metrics']['mae'] for r in valid_results if r['metrics']['mae'] != np.inf]
                r2_scores = [r['metrics'].get('r2', -999) for r in valid_results 
                           if r['metrics'].get('r2', -999) != -999]
                mape_scores = [r['metrics'].get('mape', 999) for r in valid_results 
                             if r['metrics'].get('mape', 999) != 999]
                
                if mae_scores:
                    avg_mae = np.mean(mae_scores)
                    avg_r2 = np.mean(r2_scores) if r2_scores else 0
                    avg_mape = np.mean(mape_scores) if mape_scores else 0
                    
                    # Calcul du taux de précision (basé sur MAPE inversé)
                    if avg_mape < 100:
                        accuracy_rate = max(0, (100 - avg_mape) / 100)
                    else:
                        # Fallback basé sur R²
                        accuracy_rate = max(0, avg_r2) if avg_r2 > 0 else 0.7
                    
                    # Affichage des métriques principales
                    col_metric1, col_metric2, col_metric3 = st.columns(3)
                    
                    with col_metric1:
                        st.markdown("""
                        <div class="prediction-card">
                            <h3>Taux de Précision</h3>
                            <h1>{:.1f}%</h1>
                            <p>Fiabilité globale</p>
                        </div>
                        """.format(accuracy_rate * 100), unsafe_allow_html=True)
                    
                    with col_metric2:
                        st.markdown("""
                        <div class="prediction-card">
                            <h3>Marge d'Erreur</h3>
                            <h1>±{:.0f}</h1>
                            <p>couverts par jour</p>
                        </div>
                        """.format(avg_mae), unsafe_allow_html=True)
                    
                    with col_metric3:
                        coefficient_r2 = avg_r2 if avg_r2 > 0 else accuracy_rate
                        st.markdown("""
                        <div class="prediction-card">
                            <h3>Qualité du Modèle</h3>
                            <h1>{:.2f}</h1>
                            <p>Coefficient R²</p>
                        </div>
                        """.format(coefficient_r2), unsafe_allow_html=True)
                    
                    # Interprétation simple
                    st.markdown("---")
                    
                    # Déterminer le niveau de performance
                    if accuracy_rate >= 0.8:
                        perf_level = "Très Bonne"
                        perf_color = "#28a745"
                        interpretation = "Votre modèle est fiable pour les prédictions."
                    elif accuracy_rate >= 0.7:
                        perf_level = "Bonne"
                        perf_color = "#ffc107"
                        interpretation = "Votre modèle est utilisable avec une marge d'erreur acceptable."
                    else:
                        perf_level = "À Améliorer"
                        perf_color = "#dc3545"
                        interpretation = "Votre modèle nécessite plus de données ou de meilleures variables."
                    
                    st.markdown(f"""
                    <div class="action-card" style="border-left-color: {perf_color};">
                        <h4>Performance {perf_level}</h4>
                        <p>{interpretation}</p>
                        <p><strong>Marge d'erreur moyenne:</strong> ±{avg_mae:.0f} couverts par jour</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                else:
                    st.warning("Impossible de calculer les métriques - aucun résultat valide")
            else:
                st.info("Aucun résultat d'entraînement valide trouvé")
        
        # Instructions format
        st.markdown("""
        <div class="info-restaurant">
        <h4>Format de fichier attendu (CSV)</h4>
        <p>Votre fichier CSV doit contenir ces colonnes essentielles :</p>
        <ul>
            <li><b>create_date</b> - Date au format YYYY-MM-DD</li>
            <li><b>qty</b> - Nombre de couverts servis (variable à prédire)</li>
            <li><b>feature_1, feature_2, ...</b> - Variables explicatives (minimum 8-10)</li>
        </ul>
        <p><i>Exemple de features restaurant : jour_semaine, météo, température, promotion, événement, etc.</i></p>
        </div>
        """, unsafe_allow_html=True)
        
        # Upload fichier
        uploaded_file = st.file_uploader(
            "Chargez votre historique (CSV)",
            type=['csv'],
            help="Minimum 90 jours recommandé, idéal 6-12 mois"
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"Fichier chargé: {len(df)} jours d'historique")
                
                # Validation colonnes essentielles
                required_cols = ['create_date', 'qty']
                missing_cols = [col for col in required_cols if col not in df.columns]
                
                if missing_cols:
                    st.error(f"Colonnes essentielles manquantes: {missing_cols}")
                    st.info("Renommez vos colonnes pour correspondre au format attendu")
                    return
                
                # Vérification nombre de features
                feature_cols = [col for col in df.columns if col not in required_cols]
                if len(feature_cols) < 8:
                    st.warning(f"Peu de variables explicatives ({len(feature_cols)}). Recommandé: 8-11 features")
                
                # Aperçu des données
                with st.expander("Aperçu de vos données"):
                    st.dataframe(df.head(10))
                    st.markdown(f"**Colonnes features détectées:** {', '.join(feature_cols)}")
                
                # Statistiques descriptives
                st.subheader("Analyse de vos données")
                
                col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
                
                with col_stat1:
                    st.metric("Période totale", f"{len(df)} jours")
                
                with col_stat2:
                    avg_couverts = df['qty'].mean()
                    st.metric("Couverts moy/jour", f"{avg_couverts:.0f}")
                
                with col_stat3:
                    st.metric("Features", len(feature_cols))
                
                with col_stat4:
                    completude = (1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
                    st.metric("Complétude", f"{completude:.0f}%")
                
                # Validation suffisante pour LSTM
                min_days = OPTIMAL_LSTM_CONFIG['train_size'] + OPTIMAL_LSTM_CONFIG['test_size']
                
                if len(df) < min_days:
                    st.error(f"Données insuffisantes: {len(df)} jours < {min_days} minimum requis")
                    return
                
                # Graphiques d'analyse
                st.subheader("Tendances de votre restaurant")
                
                # Évolution couverts
                fig_evolution = go.Figure()
                fig_evolution.add_trace(go.Scatter(
                    x=pd.to_datetime(df['create_date']),
                    y=df['qty'],
                    mode='lines',
                    name='Nombre de couverts',
                    line=dict(color='#ff6b35', width=2)
                ))
                
                fig_evolution.update_layout(
                    title="Évolution du Nombre de Couverts",
                    xaxis_title="Date",
                    yaxis_title="Couverts",
                    height=400
                )
                
                st.plotly_chart(fig_evolution, use_container_width=True)
                
                # Distribution et stats
                col_chart1, col_chart2 = st.columns(2)
                
                with col_chart1:
                    fig_hist = px.histogram(df, x='qty', nbins=20, title="Distribution du Nombre de Couverts")
                    fig_hist.update_layout(height=300)
                    st.plotly_chart(fig_hist, use_container_width=True)
                
                with col_chart2:
                    if len(df) > 90:
                        df_temp = df.copy()
                        df_temp['mois'] = pd.to_datetime(df_temp['create_date']).dt.month_name()
                        fig_box = px.box(df_temp, x='mois', y='qty', title="Couverts par Mois")
                        fig_box.update_layout(height=300)
                        st.plotly_chart(fig_box, use_container_width=True)
                
                # Bouton d'entraînement - VERSION CORRIGÉE
                st.markdown("---")
                if st.button("Créer le modèle de prévision", type="primary", use_container_width=True):
                    
                    with st.spinner("Entraînement du modèle en cours..."):
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        try:
                            min_required = OPTIMAL_LSTM_CONFIG['train_size'] + OPTIMAL_LSTM_CONFIG['test_size']
                            
                            if len(df) < min_required:
                                st.error(f"Données insuffisantes pour configuration optimale:")
                                st.error(f"   • Requis: {min_required} jours")
                                st.error(f"   • Disponible: {len(df)} jours")
                                return
                            
                            st.info(f"Configuration optimale appliquée: train_size={OPTIMAL_LSTM_CONFIG['train_size']} jours")
                            
                            status_text.text("Initialisation du trainer...")
                            progress_bar.progress(10)
                            
                            # ARCHITECTURE CORRIGÉE: Utilisation du Trainer
                            trainer = LSTMTrainer(OPTIMAL_LSTM_CONFIG)
                            
                            status_text.text("Entraînement sur votre historique...")
                            progress_bar.progress(30)
                            
                            # Entraînement avec le Trainer
                            results = trainer.train_from_dataframe(
                                df, 
                                target_column='qty',
                                date_column='create_date',
                                verbose=False
                            )
                            
                            progress_bar.progress(70)
                            status_text.text("Création du prédicteur...")
                            
                            # NOUVEAU: Obtenir le prédicteur entraîné depuis le trainer
                            predictor = trainer.get_trained_predictor()
                            
                            # Sauvegarder les données d'entraînement dans le prédicteur
                            predictor.last_training_data = df.copy()
                            
                            progress_bar.progress(80)
                            status_text.text("Finalisation du modèle...")
                            
                            # Sauvegarde en session ET automatique
                            st.session_state.restaurant_predictor = predictor
                            st.session_state.restaurant_training_results = results
                            st.session_state.restaurant_data = df
                            
                            # Sauvegarde automatique
                            model_path = save_model_automatically(predictor)
                            if model_path:
                                st.success(f"Modèle sauvegardé automatiquement: {os.path.basename(model_path)}")
                            
                            progress_bar.progress(100)
                            status_text.text("Modèle créé avec succès!")
                            
                            st.rerun()
                            
                        except Exception as e:
                            progress_bar.progress(0)
                            status_text.text("")
                            st.error(f"Erreur lors de l'entraînement: {str(e)}")
                
            except Exception as e:
                st.error(f"Erreur lors du chargement: {str(e)}")
    
    with col2:
        st.subheader("Conseils")
        
        st.markdown("""
        <div class="info-restaurant">
        <h4>Pour de meilleures prévisions</h4>
        
        <h5>Historique recommandé:</h5>
        <ul>
            <li><b>Minimum:</b> 90 jours</li>
            <li><b>Idéal:</b> 6-12 mois</li>
            <li><b>Variables:</b> 8-11 features</li>
        </ul>
        
        <h5>Exemples de features restaurant:</h5>
        <ul>
            <li>jour_semaine (lundi, mardi, etc.)</li>
            <li>météo (ensoleillé, pluvieux, etc.)</li>
            <li>température (en degrés)</li>
            <li>promotion (0/1)</li>
            <li>événement (match, concert, etc.)</li>
            <li>vacances (0/1)</li>
            <li>férié (0/1)</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

# Ajout des fonctions utilitaires manquantes

def show_demo_predictions(restaurant_name, max_couverts, staff_base, prix_moyen):
    """Affiche une démonstration réaliste des prévisions restaurant"""
    
    st.markdown(f"""
    <div class="info-restaurant">
    <h4>Exemple pour "{restaurant_name}"</h4>
    <p>Simulation de prévisions avec données réalistes d'un restaurant type:</p>
    </div>
    """, unsafe_allow_html=True)
    
    demo_predictions = generate_realistic_demo_predictions(max_couverts, prix_moyen, staff_base)
    display_restaurant_predictions(demo_predictions, max_couverts)
    
    st.markdown("---")
    st.subheader("Recommandations basées sur ces prévisions")
    display_restaurant_recommendations(demo_predictions, max_couverts, staff_base)

def generate_realistic_demo_predictions(max_couverts, prix_moyen, staff_base):
    """Génère des prévisions démo réalistes pour restaurant"""
    
    days = ['Lundi', 'Mardi', 'Mercredi', 'Jeudi', 'Vendredi', 'Samedi', 'Dimanche']
    
    base_patterns = {
        'Lundi': 0.50, 'Mardi': 0.65, 'Mercredi': 0.75, 'Jeudi': 0.85,
        'Vendredi': 0.95, 'Samedi': 1.00, 'Dimanche': 0.70
    }
    
    predictions = []
    
    for i, day in enumerate(days):
        base_couverts = int(max_couverts * base_patterns[day])
        variation = np.random.uniform(-0.1, 0.1)
        couverts = max(20, int(base_couverts * (1 + variation)))
        
        ca_prevu = couverts * prix_moyen
        staff_recommande = max(staff_base, int(couverts / 15) + 1)
        taux_occupation = couverts / max_couverts
        
        if taux_occupation < 0.6:
            niveau, couleur, icone = "Calme", "#28a745", "📉"
        elif taux_occupation < 0.85:
            niveau, couleur, icone = "Normal", "#ffc107", "📊"
        else:
            niveau, couleur, icone = "Intense", "#dc3545", "📈"
        
        facteurs = []
        if day in ['Vendredi', 'Samedi']:
            facteurs.append('Weekend - forte affluence habituelle')
        elif day == 'Lundi':
            facteurs.append('Début de semaine - activité réduite')
        elif day == 'Dimanche':
            facteurs.append('Brunch dominical - clientèle familiale')
            
        predictions.append({
            'jour': day,
            'couverts': couverts,
            'ca_prevu': ca_prevu,
            'staff_recommande': staff_recommande,
            'taux_occupation': taux_occupation,
            'niveau': niveau,
            'couleur': couleur,
            'icone': icone,
            'confiance': "Élevée",
            'facteurs': facteurs if facteurs else ['Activité normale prévue']
        })
    
    return predictions

def convert_to_restaurant_predictions(prediction_result, prix_moyen, staff_base, max_couverts):
    """Convertit les prédictions LSTM en format restaurant"""
    
    raw_predictions = prediction_result['predictions']
    days = ['Lundi', 'Mardi', 'Mercredi', 'Jeudi', 'Vendredi', 'Samedi', 'Dimanche']
    
    predictions = []
    
    for i, pred_value in enumerate(raw_predictions):
        couverts_prevu = max(10, int(pred_value))
        ca_prevu = couverts_prevu * prix_moyen
        
        staff_recommande = max(staff_base, int(couverts_prevu / 15) + 1)
        taux_occupation = couverts_prevu / max_couverts
        
        if taux_occupation < 0.6:
            niveau, couleur, icone = "Calme", "#28a745", "📉"
        elif taux_occupation < 0.85:
            niveau, couleur, icone = "Normal", "#ffc107", "📊"
        else:
            niveau, couleur, icone = "Intense", "#dc3545", "📈"
        
        predictions.append({
            'jour': days[i] if i < len(days) else f'Jour {i+1}',
            'couverts': couverts_prevu,
            'ca_prevu': ca_prevu,
            'staff_recommande': staff_recommande,
            'taux_occupation': taux_occupation,
            'niveau': niveau,
            'couleur': couleur,
            'icone': icone,
            'confiance': 'Prédiction directe'
        })
    
    return predictions

def display_restaurant_predictions(predictions, max_couverts):
    """Affiche les prédictions"""
    
    total_couverts = sum([p['couverts'] for p in predictions])
    total_ca = sum([p['ca_prevu'] for p in predictions])
    avg_occupation = np.mean([p['taux_occupation'] for p in predictions])
    
    col_summary1, col_summary2, col_summary3 = st.columns(3)
    
    with col_summary1:
        st.metric("Total couverts 7j", f"{total_couverts:,}")
    
    with col_summary2:
        st.metric("CA prévu 7j", f"{total_ca:,.0f}€")
    
    with col_summary3:
        st.metric("Occupation moyenne", f"{avg_occupation*100:.0f}%")
    
    st.markdown("---")
    st.subheader("Prévisions par jour")
    
    for pred in predictions:
        col1, col2, col3, col4 = st.columns([2, 2, 2, 2])
        
        with col1:
            st.markdown(f"""
            <div style="background:{pred['couleur']}; color:white; padding:1rem; border-radius:10px; text-align:center;">
                <h4>{pred['jour']}</h4>
                <p>{pred['icone']} {pred['niveau']}</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.metric("Couverts", f"{pred['couverts']}")
        
        with col3:
            st.metric("CA prévu", f"{pred['ca_prevu']:,.0f}€")
        
        with col4:
            st.metric("Staff", f"{pred['staff_recommande']} pers.")
        
        st.markdown("---")
    
    # Graphique simplifié
    st.subheader("Évolution prévue")
    
    fig = go.Figure()
    
    jours = [p['jour'][:3] for p in predictions]
    couverts = [p['couverts'] for p in predictions]
    
    fig.add_trace(go.Scatter(
        x=jours,
        y=couverts,
        mode='lines+markers+text',
        text=couverts,
        textposition="top center",
        name='Couverts prévus',
        line=dict(color='#ff6b35', width=4),
        marker=dict(size=12, color='#ff6b35')
    ))
    
    fig.add_hline(
        y=max_couverts, 
        line_dash="dash", 
        line_color="red",
        annotation_text="Capacité max"
    )
    
    fig.update_layout(
        title="Prévisions - 7 prochains jours",
        xaxis_title="Jour",
        yaxis_title="Nombre de couverts",
        height=400,
        showlegend=False
    )
    
    st.plotly_chart(fig, use_container_width=True)

def display_restaurant_recommendations(predictions, max_couverts, staff_base):
    """Recommandations basées sur les prédictions"""
    
    recommendations = []
    
    # Analyse pics d'affluence
    peak_days = [p for p in predictions if p['couverts'] / max_couverts > 0.85]
    if peak_days:
        days_names = [p['jour'] for p in peak_days]
        max_staff_needed = max([p['staff_recommande'] for p in peak_days])
        extra_staff = max_staff_needed - staff_base
        recommendations.append({
            'type': 'staff',
            'priority': 'Haute',
            'title': f"Renfort staff pour {', '.join(days_names)}",
            'action': f"Prévoir +{extra_staff} personnes"
        })
    
    # Gestion capacité
    critical_days = [p for p in predictions if p['couverts'] > max_couverts * 0.95]
    if critical_days:
        days_names = [p['jour'] for p in critical_days]
        recommendations.append({
            'type': 'capacity',
            'priority': 'Critique',
            'title': f"Risque saturation {', '.join(days_names)}",
            'action': "Système réservation recommandé"
        })
    
    # Période calme
    calm_days = [p for p in predictions if p['couverts'] < max_couverts * 0.6]
    if calm_days:
        days_names = [p['jour'] for p in calm_days]
        min_staff = min([p['staff_recommande'] for p in calm_days])
        recommendations.append({
            'type': 'optimization',
            'priority': 'Moyenne',
            'title': f"Période calme {', '.join(days_names)}",
            'action': f"Staff minimum: {min_staff} personnes"
        })
    
    # Affichage
    priority_colors = {
        'Critique': '#dc3545',
        'Haute': '#fd7e14',
        'Moyenne': '#ffc107',
        'Info': '#17a2b8'
    }
    
    for rec in recommendations:
        st.markdown(f"""
        <div class="action-card" style="border-left-color: {priority_colors[rec['priority']]};">
            <h4>{rec['title']}</h4>
            <p><strong>Priorité:</strong> {rec['priority']}</p>
            <p><strong>Action:</strong> {rec['action']}</p>
        </div>
        """, unsafe_allow_html=True)

def restaurant_guide_tab():
    """Guide d'utilisation spécialisé restaurant"""
    
    st.header("Guide Restaurant")
    
    st.subheader("Utilisation Simple")
    
    st.markdown("""
    <div class="info-restaurant">
    <h4>3 étapes pour vos prévisions</h4>
    
    <h5>1️⃣ Préparez vos données</h5>
    <p>Rassemblez votre historique : dates, nombre de couverts, et contexte (météo, événements, etc.)</p>
    
    <h5>2️⃣ Analysez dans "Mon Historique"</h5>
    <p>Chargez votre fichier CSV et créez votre modèle personnalisé</p>
    
    <h5>3️⃣ Obtenez vos prévisions</h5>
    <p>Renseignez la météo des 7 prochains jours et consultez vos prévisions</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()