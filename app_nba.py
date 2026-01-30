import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
import warnings
import os
import base64
from pathlib import Path

warnings.filterwarnings('ignore')

st.set_page_config(page_title="NBA Predictions", page_icon="🏀", layout="wide")


LOGO_DIR = Path("logos")
NBA_LOGO_PATH = LOGO_DIR / "nba_logo.png" 

# CSS
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    }
    [data-testid="stHeader"] {
        background-color: rgba(0, 0, 0, 0);
    }
    [data-testid="stMain"] {
        background-color: rgba(0, 0, 0, 0);
    }
    body, div, p, span, label, button, h1, h2, h3, h4, h5, h6 {
        color: white !important;
    }
    /* Texte noir pour les inputs et dropdowns */
    input, textarea, select, option, [data-baseweb="select"] {
        color: #1a1a2e !important;
    }
    [data-baseweb="select"] * {
        color: #1a1a2e !important;
    }
    /* Menu déroulant ouvert - forcer texte noir partout */
    [role="listbox"],
    [role="listbox"] * {
        color: #1a1a2e !important;
        background-color: white !important;
    }
    [role="option"],
    [role="option"] * {
        color: #1a1a2e !important;
        background-color: white !important;
    }
    [role="option"]:hover,
    [role="option"]:hover * {
        background-color: #e8e8e8 !important;
        color: #1a1a2e !important;
    }
    /* Cibler les spans dans le dropdown */
    [role="listbox"] span,
    [role="option"] span {
        color: #1a1a2e !important;
    }
    /* Date picker noir */
    [data-testid="stDateInput"] input,
    [data-testid="stDateInput"] {
        color: #1a1a2e !important;
    }
    input::placeholder {
        color: #666 !important;
    }
    .block-container {
        padding-top: 1rem;
    }
    .title-bar {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .glass {
        background: rgba(255,255,255,0.85);
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 6px 24px rgba(0,0,0,0.15);
        color: #1a1a2e !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

def load_image_b64(path: Path):
    if path.exists():
        return base64.b64encode(path.read_bytes()).decode("utf-8")
    return None

def team_logo(team_name: str):
    sanitized = team_name.lower().replace(" ", "_")
    for ext in ("png", "jpg", "jpeg", "webp"):
        p = LOGO_DIR / f"{sanitized}.{ext}"
        if p.exists():
            return str(p)
    return None

def display_logo_html(logo_path: str, size: int = 120):
    """Affiche le logo via HTML pour meilleure qualité"""
    if not logo_path or not Path(logo_path).exists():
        return None
    logo_b64 = base64.b64encode(Path(logo_path).read_bytes()).decode("utf-8")
    ext = Path(logo_path).suffix[1:].lower()
    mime_type = f"image/{ext}" if ext != "jpg" else "image/jpeg"
    return f'<img src="data:{mime_type};base64,{logo_b64}" style="width:{size}px; height:auto; object-fit:contain;" />'

# --- PATHS ---
DATASET_PATH = "nba_complete_dataset.csv"
MODELS_DIR = Path("models/saved_models")
MODEL_XGBOOST = MODELS_DIR / "nba_model_xgboost.pkl"
MODEL_RF = MODELS_DIR / "nba_model_rf.pkl"
MODEL_LINEAR = MODELS_DIR / "nba_model_linear.pkl"
SCALER_LINEAR = MODELS_DIR / "nba_scaler_linear.pkl"


if "model" not in st.session_state:
    st.session_state.model = None
if "scaler" not in st.session_state:
    st.session_state.scaler = None
if "model_type" not in st.session_state:
    st.session_state.model_type = "XGBoost"
if "df" not in st.session_state:
    st.session_state.df = None

def load_model_and_scaler(model_type):
    """Charge le modèle et le scaler correspondant."""
    if model_type == "XGBoost":
        model = joblib.load(MODEL_XGBOOST)
        scaler = None
    elif model_type == "Random Forest":
        model = joblib.load(MODEL_RF)
        scaler = None
    else:  # Linear Regression
        model = joblib.load(MODEL_LINEAR)
        scaler = joblib.load(SCALER_LINEAR)
    return model, scaler

with st.spinner("⏳ Chargement du système..."):
    try:
        if st.session_state.df is None:
            df = pd.read_csv(DATASET_PATH)
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date")
            st.session_state.df = df
        
        df = st.session_state.df
        teams = sorted(list(set(df["home_team"].unique()).union(set(df["away_team"].unique()))))
        
    except Exception as e:
        st.error(f"❌ Erreur: {e}")
        import traceback
        st.write(traceback.format_exc())
        st.stop()

# --- UI ---
header_col1, header_col2 = st.columns([1,4])
nba_logo_b64 = load_image_b64(NBA_LOGO_PATH)
with header_col1:
    if nba_logo_b64:
        st.image(f"data:image/png;base64,{nba_logo_b64}", width=90)
    else:
        st.markdown("### 🏀 NBA")
with header_col2:
    st.title("NBA Predictions")

# --- Sélection du modèle ---
st.markdown("### Choix du modèle :")
col_model, col_spacer = st.columns([1, 1])
with col_model:
    selected_model = st.selectbox(
        "Modèle",
        options=["XGBoost", "Random Forest", "Régression Linéaire"],
        index=0 if st.session_state.model_type == "XGBoost" else (1 if st.session_state.model_type == "Random Forest" else 2),
        label_visibility="collapsed"
    )

if selected_model != st.session_state.model_type:
    st.session_state.model_type = selected_model
    st.rerun()

# Charger le modèle choisi
if st.session_state.model is None or st.session_state.model_type != st.session_state.get("last_model_type"):
    model, scaler = load_model_and_scaler(st.session_state.model_type)
    st.session_state.model = model
    st.session_state.scaler = scaler
    st.session_state.last_model_type = st.session_state.model_type

model = st.session_state.model
scaler = st.session_state.scaler
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("🏠 Domicile")
    home_team = st.selectbox("Équipe", teams, key="h")
    home_star = st.checkbox("Star absente", key="hs")

with col2:
    st.subheader("✈️ Extérieur")
    away_team = st.selectbox("Équipe", teams, key="a", index=1 if len(teams) > 1 else 0)
    away_star = st.checkbox("Star absente", key="as")

st.subheader("📅 Date")
game_date = st.date_input("Sélectionne la date", datetime.now() + timedelta(days=1))

st.markdown("---")

if st.button("🔮 Prédire", type="primary", use_container_width=True):
    if home_team == away_team:
        st.error("❌ Équipes différentes requises!")
    else:
        progress_container = st.container()
        progress_bar = progress_container.progress(0)
        status_text = progress_container.empty()
        
        try:
            game_date_pd = pd.to_datetime(game_date)
            
            # Étape 1: Récupérer stats home
            status_text.info("📊 Récupération stats domicile...")
            progress_bar.progress(20)
            
            team_games = df[(df["home_team"] == home_team) | (df["away_team"] == home_team)].copy()
            team_games = team_games[team_games["date"] < game_date_pd]
            if team_games.empty:
                st.error(f"❌ Pas de données pour {home_team}")
                st.stop()
            
            last_game = team_games.iloc[-1]
            if last_game["home_team"] == home_team:
                s_home = {
                    "elo": last_game["home_elo"], 
                    "streak": last_game["home_streak"],
                    "l5_pts": last_game["home_last5_pts"], 
                    "l5_allowed": last_game["home_last5_allowed"],
                    "last_date": last_game["date"]
                }
            else:
                s_home = {
                    "elo": last_game["away_elo"], 
                    "streak": last_game["away_streak"],
                    "l5_pts": last_game["away_last5_pts"], 
                    "l5_allowed": last_game["away_last5_allowed"],
                    "last_date": last_game["date"]
                }
            
            # Étape 2: Récupérer stats away
            status_text.info("📊 Récupération stats extérieur...")
            progress_bar.progress(40)
            
            team_games = df[(df["home_team"] == away_team) | (df["away_team"] == away_team)].copy()
            team_games = team_games[team_games["date"] < game_date_pd]
            if team_games.empty:
                st.error(f"❌ Pas de données pour {away_team}")
                st.stop()
            
            last_game = team_games.iloc[-1]
            if last_game["home_team"] == away_team:
                s_away = {
                    "elo": last_game["home_elo"], 
                    "streak": last_game["home_streak"],
                    "l5_pts": last_game["home_last5_pts"], 
                    "l5_allowed": last_game["home_last5_allowed"],
                    "last_date": last_game["date"]
                }
            else:
                s_away = {
                    "elo": last_game["away_elo"], 
                    "streak": last_game["away_streak"],
                    "l5_pts": last_game["away_last5_pts"], 
                    "l5_allowed": last_game["away_last5_allowed"],
                    "last_date": last_game["date"]
                }
            
            # Étape 3: Préparer les données
            status_text.info("🔧 Préparation des données...")
            progress_bar.progress(60)
            
            h_rest = (game_date_pd - s_home["last_date"]).days
            a_rest = (game_date_pd - s_away["last_date"]).days
            
            raw_data = pd.DataFrame([{
                "home_rest": min(h_rest, 7), 
                "away_rest": min(a_rest, 7),
                "home_is_b2b": int(h_rest <= 1), 
                "away_is_b2b": int(a_rest <= 1),
                "home_streak": s_home["streak"], 
                "away_streak": s_away["streak"],
                "elo_diff": s_home["elo"] - s_away["elo"],
                "home_last5_pts": s_home["l5_pts"], 
                "home_last5_allowed": s_home["l5_allowed"],
                "away_last5_pts": s_away["l5_pts"], 
                "away_last5_allowed": s_away["l5_allowed"],
                "home_star_missing": int(home_star), 
                "away_star_missing": int(away_star)
            }])
            
            # Étape 4: Prédiction
            status_text.info(f"🧠 Prédiction avec {st.session_state.model_type}...")
            progress_bar.progress(90)
            
            # Normaliser si régression linéaire
            if st.session_state.model_type == "Régression Linéaire" and scaler is not None:
                raw_data_scaled = scaler.transform(raw_data)
                prob_home_win = float(model.predict(raw_data_scaled)[0])
                prob_home_win = np.clip(prob_home_win, 0.0, 1.0)
            else:
                prob_home_win = float(model.predict_proba(raw_data)[0][1])
            
            # Résultats
            progress_bar.progress(100)
            status_text.success("✅ Terminé!")
            
            st.markdown("---")
            st.markdown("## 📊 Résultats")
            
            if prob_home_win > 0.5:
                winner = home_team
                prob = prob_home_win
            else:
                winner = away_team
                prob = 1 - prob_home_win
            
            col_h, col_vs, col_a = st.columns([2, 1, 2])
            with col_h:
                st.markdown(f"### {home_team}")
                logo_path = team_logo(home_team)
                if logo_path:
                    st.markdown(display_logo_html(logo_path, 120), unsafe_allow_html=True)
                if home_star:
                    st.markdown("⚠️ *Star absente*")
                st.metric("ELO", f"{s_home['elo']:.0f}")
                st.metric("Streak", f"{s_home['streak']:+d}")
            
            with col_vs:
                st.markdown("### VS")
            
            with col_a:
                st.markdown(f"### {away_team}")
                logo_path = team_logo(away_team)
                if logo_path:
                    st.markdown(display_logo_html(logo_path, 120), unsafe_allow_html=True)
                if away_star:
                    st.markdown("⚠️ *Star absente*")
                st.metric("ELO", f"{s_away['elo']:.0f}")
                st.metric("Streak", f"{s_away['streak']:+d}")
            
            st.markdown("---")
            st.markdown("### 🏆 Vainqueur")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"## **{winner.upper()}**")
                logo_path = team_logo(winner)
                if logo_path:
                    st.markdown(display_logo_html(logo_path, 120), unsafe_allow_html=True)
            with col2:
                st.metric("Probabilité", f"{prob:.1%}")
            with col3:
                st.metric("Cote min", f"{1/prob:.2f}")
            
            st.markdown("### 📈 Probabilités détaillées")
            col_p1, col_p2 = st.columns(2)
            with col_p1:
                st.metric(f"{home_team}", f"{prob_home_win:.1%}")
                st.progress(prob_home_win)
            with col_p2:
                st.metric(f"{away_team}", f"{1-prob_home_win:.1%}")
                st.progress(1 - prob_home_win)

            # Infos supplémentaires
            st.markdown("---")
            st.markdown("## 🥊 Head-to-Head (avant cette date)")

            def team_win(row, team_name):
                if row["home_team"] == team_name:
                    return int(row["target_home_win"] == 1)
                return int(row["target_home_win"] == 0)

            h2h = df[((df["home_team"] == home_team) & (df["away_team"] == away_team)) |
                     ((df["home_team"] == away_team) & (df["away_team"] == home_team))]
            h2h = h2h[h2h["date"] < game_date_pd].sort_values("date", ascending=False)

            if h2h.empty:
                st.info("Pas d'historique direct disponible avant cette date.")
            else:
                last5 = h2h.head(5).copy()
                last5["winner"] = last5.apply(lambda r: r["home_team"] if r["target_home_win"] else r["away_team"], axis=1)
                home_wins = sum(team_win(last5.iloc[i], home_team) for i in range(len(last5)))
                away_wins = len(last5) - home_wins
                st.write(f"Derniers duels (5 max) : {home_team} {home_wins} - {away_wins} {away_team}")
                st.dataframe(last5[["date", "home_team", "away_team", "winner"]], use_container_width=True)

            # Forme récente
            st.markdown("## 📈 Forme récente (10 derniers matchs)")

            def team_recent_form(team_name):
                g = df[(df["home_team"] == team_name) | (df["away_team"] == team_name)]
                g = g[g["date"] < game_date_pd].sort_values("date", ascending=False).head(10)
                if g.empty:
                    return None
                wins = g.apply(lambda r: team_win(r, team_name), axis=1).sum()
                elo_vals = g.apply(lambda r: r["home_elo"] if r["home_team"] == team_name else r["away_elo"], axis=1)
                return {
                    "games": len(g),
                    "wins": wins,
                    "win_pct": wins / len(g),
                    "elo_mean": elo_vals.mean(),
                    "elo_last": elo_vals.iloc[0]
                }

            form_home = team_recent_form(home_team)
            form_away = team_recent_form(away_team)

            col_f1, col_f2 = st.columns(2)
            with col_f1:
                if form_home:
                    st.metric(f"{home_team} (10 derniers)", f"{form_home['wins']}/{form_home['games']}", delta=f"{form_home['win_pct']*100:.1f}%")
                    st.metric("ELO moyen", f"{form_home['elo_mean']:.0f}")
                else:
                    st.info("Pas assez de matchs pour domicile")
            with col_f2:
                if form_away:
                    st.metric(f"{away_team} (10 derniers)", f"{form_away['wins']}/{form_away['games']}", delta=f"{form_away['win_pct']*100:.1f}%")
                    st.metric("ELO moyen", f"{form_away['elo_mean']:.0f}")
                else:
                    st.info("Pas assez de matchs pour extérieur")

            # Stats saison
            st.markdown("## 📉 Stats saison en cours")
            current_season = game_date_pd.year

            def season_stats(team_name):
                g = df[((df["home_team"] == team_name) | (df["away_team"] == team_name)) & (df["season"] == current_season)]
                if g.empty:
                    return None
                wins = g.apply(lambda r: team_win(r, team_name), axis=1).sum()
                total = len(g)
                home_g = g[g["home_team"] == team_name]
                away_g = g[g["away_team"] == team_name]
                home_w = home_g["target_home_win"].sum()
                away_w = away_g.apply(lambda r: 1 - r["target_home_win"], axis=1).sum()
                return {
                    "record": f"{wins}-{total-wins}",
                    "win_pct": wins/total,
                    "home_record": f"{home_w}-{len(home_g)-home_w}",
                    "away_record": f"{away_w}-{len(away_g)-away_w}"
                }

            season_home = season_stats(home_team)
            season_away = season_stats(away_team)

            col_s1, col_s2 = st.columns(2)
            with col_s1:
                if season_home:
                    st.metric(f"{home_team} {current_season}", season_home['record'], delta=f"{season_home['win_pct']*100:.1f}%")
                    st.caption(f"Domicile: {season_home['home_record']} | Extérieur: {season_home['away_record']}")
                else:
                    st.info("Pas de stats saison pour domicile")
            with col_s2:
                if season_away:
                    st.metric(f"{away_team} {current_season}", season_away['record'], delta=f"{season_away['win_pct']*100:.1f}%")
                    st.caption(f"Domicile: {season_away['home_record']} | Extérieur: {season_away['away_record']}")
                else:
                    st.info("Pas de stats saison pour extérieur")
            
        except Exception as e:
            st.error(f"❌ Erreur: {e}")
            import traceback
            st.write(traceback.format_exc())

st.markdown("---")
st.caption(f"*Modèle: {st.session_state.model_type} - Version optimisée pour Streamlit*")
