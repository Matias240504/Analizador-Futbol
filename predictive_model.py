"""
Script Modular de Ciencia de Datos y Machine Learning para Trading Deportivo.
Modelos Predictivos:
1. Goles y Marcador Exacto (Poisson).
2. Córneres Totales y por Equipo (XGBoost Regressor).
3. Tarjetas Totales y por Equipo (Modelo Ponderado con Árbitro).

Desarrollado con soccerdata (FBref) y XGBoost.
"""

import time
import sys
import random
import warnings
import pandas as pd
import numpy as np
import scipy.stats as stats
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Desactivar advertencias de pandas sobre indexación
warnings.filterwarnings('ignore')

# Configuración global del retraso para evitar bloqueos de IP
DELAY_SECONDS = 4


def sleep_delay(seconds=DELAY_SECONDS):
    """Implementa una espera para respetar los límites de velocidad de FBref."""
    print(f"[INFO] Esperando {seconds} segundos para evitar bloqueo de IP...")
    time.sleep(seconds)


def flatten_columns(df):
    """Aplanar MultiIndex en las columnas de DataFrames de soccerdata."""
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            '_'.join(col).strip() if isinstance(col, tuple) else col 
            for col in df.columns
        ]
    return df


def find_column_by_pattern(df, patterns):
    """Encuentra un nombre de columna que contenga alguno de los patrones de búsqueda."""
    for col in df.columns:
        for pattern in patterns:
            if pattern.lower() in col.lower():
                return col
    return None


import threading

class ThreadRunner(threading.Thread):
    def __init__(self, func, *args, **kwargs):
        super().__init__()
        self.func = func
        self.args = args
        self.kwargs = kwargs
        self.result = None
        self.error = None

    def run(self):
        try:
            self.result = self.func(*self.args, **self.kwargs)
        except Exception as e:
            self.error = e

def run_with_timeout(func, args=(), kwargs={}, timeout=15):
    runner = ThreadRunner(func, *args, **kwargs)
    runner.daemon = True
    runner.start()
    runner.join(timeout)
    if runner.is_alive():
        raise TimeoutError("La operación de soccerdata superó el tiempo límite establecido (posible conflicto de Selenium/Chrome).")
    if runner.error:
        raise runner.error
    return runner.result


# =====================================================================
# 1. Función para Listar Equipos Exactos (Evitar KeyError)
# =====================================================================
def listar_equipos_exactos(liga="ENG-Premier League", temporada="2023-2024"):
    """
    Extrae el calendario y lista los nombres exactos de los equipos 
    según la base de datos de FBref para evitar errores KeyError.
    """
    import soccerdata as sd
    print(f"\n=== LISTANDO EQUIPOS EXACTOS PARA {liga} ({temporada}) ===")
    try:
        fbref = run_with_timeout(lambda: sd.FBref(leagues=liga, seasons=temporada), timeout=15)
        sleep_delay(2)
        sched = run_with_timeout(lambda: fbref.read_schedule(), timeout=15)
        
        if sched.empty:
            print("[ERROR] El calendario retornado está vacío.")
            return []
            
        equipos = sorted(list(set(sched['home_team'].tolist() + sched['away_team'].tolist())))
        print(f"[OK] Se encontraron {len(equipos)} equipos registrados en FBref:")
        for idx, equipo in enumerate(equipos, 1):
            print(f"  {idx:02d}. {equipo}")
        return equipos
    except Exception as e:
        print(f"[ERROR] No se pudieron listar los equipos: {e}")
        print("[SUGERENCIA] Es posible que FBref esté bloqueando la petición o que Selenium esté teniendo problemas.")
        return []


# =====================================================================
# Generador de Datos Sintéticos Realistas (Modo Fallback / Simulación)
# =====================================================================
def generar_datos_sinteticos_realistas(liga="INT-World Cup", temporada="2026"):
    """
    Genera un conjunto de datos sintéticos mundialistas con la misma estructura 
    para asegurar la ejecución continua si falla la extracción web.
    """
    print("\n[FALLBACK] Generando datos sintéticos estructurados para entrenamiento...")
    
    # REEMPLAZAR esta lista de equipos por selecciones del Mundial, incluyendo tus objetivos
    equipos = [
        "Netherlands", "Japan", "Argentina", "France", "Brazil", 
        "Germany", "Spain", "England", "Morocco", "Croatia", 
        "Uruguay", "USA", "Mexico", "Portugal", "Italy", "Belgium"
    ]
    arbitros = ["Anthony Taylor", "Michael Oliver", "Paul Tierney", "Simon Hooper", "Jarred Gillett"]
    
    fechas = pd.date_range(start="2023-08-11", periods=38, freq="W")
    partidos = []
    
    # Crear un calendario ida y vuelta
    game_counter = 1
    for round_num in range(1, 39):
        # Emparejamiento aleatorio para simulación
        random.seed(round_num)
        np.random.seed(round_num)
        shuffled_teams = list(equipos)
        random.shuffle(shuffled_teams)
        
        fecha = fechas[round_num - 1]
        
        for i in range(0, len(shuffled_teams), 2):
            home = shuffled_teams[i]
            away = shuffled_teams[i+1]
            referee = random.choice(arbitros)
            
            # Goles
            home_goals = np.random.poisson(lam=1.6)
            away_goals = np.random.poisson(lam=1.2)
            
            # xG
            home_xg = max(0.1, home_goals + np.random.normal(0, 0.4))
            away_xg = max(0.1, away_goals + np.random.normal(0, 0.4))
            
            # Posesión
            home_poss = int(np.clip(np.random.normal(50, 10), 30, 70))
            away_poss = 100 - home_poss
            
            # Tiros a puerta
            home_sot = int(np.clip(home_goals + np.random.poisson(lam=3), 0, 15))
            away_sot = int(np.clip(away_goals + np.random.poisson(lam=2), 0, 15))
            
            # Córneres
            home_corners = int(np.clip(np.random.poisson(lam=5.5), 0, 15))
            away_corners = int(np.clip(np.random.poisson(lam=4.2), 0, 15))
            
            # Centros
            home_crosses = int(np.clip(home_corners * 2.5 + np.random.normal(0, 3), 2, 40))
            away_crosses = int(np.clip(away_corners * 2.5 + np.random.normal(0, 3), 2, 40))
            
            # Faltas e Tarjetas
            home_fouls = int(np.clip(np.random.poisson(lam=11), 3, 25))
            away_fouls = int(np.clip(np.random.poisson(lam=12), 3, 25))
            
            # Tarjetas según el árbitro
            ref_bias = arbitros.index(referee) * 0.5 - 1.0  # sesgo del árbitro (-1 a 1 tarjetas)
            home_cards = int(np.clip(np.random.poisson(lam=2.0 + ref_bias * 0.3), 0, 8))
            away_cards = int(np.clip(np.random.poisson(lam=2.3 + ref_bias * 0.3), 0, 8))
            
            # Ficha local
            partidos.append({
                'league': liga, 'season': temporada, 'team': home, 'opponent': away,
                'venue': 'Home', 'date': fecha, 'GF': home_goals, 'GA': away_goals,
                'Poss': home_poss, 'Expected_xG': home_xg, 'Expected_xGA': away_xg,
                'Performance_SoT': home_sot, 'Performance_Fls': home_fouls,
                'Performance_CrdY': home_cards, 'Performance_CrdR': 0 if random.random() > 0.05 else 1,
                'Pass_Types_CK': home_corners, 'Pass_Types_Crs': home_crosses,
                'Referee': referee, 'game': f"{fecha.strftime('%Y-%m-%d')} {home}-{away}"
            })
            
            # Ficha visitante
            partidos.append({
                'league': liga, 'season': temporada, 'team': away, 'opponent': home,
                'venue': 'Away', 'date': fecha, 'GF': away_goals, 'GA': home_goals,
                'Poss': away_poss, 'Expected_xG': away_xg, 'Expected_xGA': home_xg,
                'Performance_SoT': away_sot, 'Performance_Fls': away_fouls,
                'Performance_CrdY': away_cards, 'Performance_CrdR': 0 if random.random() > 0.05 else 1,
                'Pass_Types_CK': away_corners, 'Pass_Types_Crs': away_crosses,
                'Referee': referee, 'game': f"{fecha.strftime('%Y-%m-%d')} {home}-{away}"
            })
            
            game_counter += 1
            
    df = pd.DataFrame(partidos)
    df = df.set_index(['league', 'season', 'team', 'game'])
    return df


# =====================================================================
# 2. Pipeline de Datos y Extracción con Soccerdata
# =====================================================================
class FootballPredictivePipeline:
    def __init__(self, league="ENG-Premier League", season="2023-2024"):
        self.league = league
        self.season = season
        self.df_data = None
        self.teams_list = []
        self.ref_stats = {}
        self.league_avg_fouls = 12.0
        self.league_avg_cards = 3.5
        
        # Modelos
        self.xgb_corners_total = None
        self.xgb_corners_home = None
        self.xgb_corners_away = None

    def load_data(self):
        """Descarga datos usando soccerdata o recurre a simulación si hay bloqueos."""
        import soccerdata as sd
        try:
            print(f"\n[INFO] Intentando extraer datos reales de FBref para {self.league} ({self.season})...")
            # Inicializar con timeout de 20 segundos para evitar hangs de Selenium
            fbref = run_with_timeout(lambda: sd.FBref(leagues=self.league, seasons=self.season), timeout=120)
            
            # 1. Leer estadísticas de programación y resultados básicos del partido
            print("[INFO] Extrayendo match stats: 'schedule'...")
            sleep_delay(DELAY_SECONDS)
            df_schedule = run_with_timeout(lambda: fbref.read_team_match_stats(stat_type="schedule"), timeout=30)
            
            # 2. Leer estadísticas de tiro (shooting)
            print("[INFO] Extrayendo match stats: 'shooting'...")
            sleep_delay(DELAY_SECONDS)
            df_shooting = run_with_timeout(lambda: fbref.read_team_match_stats(stat_type="shooting"), timeout=30)
            
            # 3. Leer estadísticas misceláneas (misc)
            print("[INFO] Extrayendo match stats: 'misc'...")
            sleep_delay(DELAY_SECONDS)
            df_misc = run_with_timeout(lambda: fbref.read_team_match_stats(stat_type="misc"), timeout=30)
            
            if df_schedule.empty:
                raise ValueError("No se obtuvieron datos de la programación (FBref bloqueado o vacío).")

            # Aplanar multi-index en columnas
            df_sched_flat = flatten_columns(df_schedule)
            df_shoot_flat = flatten_columns(df_shooting)
            df_misc_flat = flatten_columns(df_misc)
            
            # Unir tablas
            # El índice en soccerdata es (league, season, team, game)
            print("[INFO] Integrando tablas de FBref...")
            df_merged = df_sched_flat.join(df_shoot_flat, lsuffix='_sched', rsuffix='_shoot')
            df_merged = df_merged.join(df_misc_flat, rsuffix='_misc')
            
            # Renombrar columnas clave usando búsqueda difusa de patrones
            self._process_and_map_columns(df_merged)
            
        except Exception as e:
            print(f"\n[ADVERTENCIA] Error en la extracción web o bloqueo de IP: {e}")
            print("[INFO] Activando fallback de datos sintéticos realistas para el entrenamiento.")
            df_synthetic = generar_datos_sinteticos_realistas(self.league, self.season)
            self._process_and_map_columns(df_synthetic)

    def _process_and_map_columns(self, df):
        """Mapea dinámicamente columnas según patrones para blindar el script ante cambios en FBref."""
        df = df.reset_index()
        
        # Mapeo por patrones
        col_mappings = {
            'date': find_column_by_pattern(df, ['date']),
            'team': find_column_by_pattern(df, ['team']),
            'opponent': find_column_by_pattern(df, ['opponent']),
            'venue': find_column_by_pattern(df, ['venue']),
            'GF': find_column_by_pattern(df, ['GF', 'Performance_Gls', 'Gls']),
            'GA': find_column_by_pattern(df, ['GA']),
            'Poss': find_column_by_pattern(df, ['Poss', 'possession']),
            'xG': find_column_by_pattern(df, ['Expected_xG', 'xG']),
            'xGA': find_column_by_pattern(df, ['Expected_xGA', 'xGA', 'Expected_xG_pass']),
            'SoT': find_column_by_pattern(df, ['Performance_SoT', 'SoT', 'shots_on_target']),
            'Fls': find_column_by_pattern(df, ['Performance_Fls', 'Fls', 'fouls_committed']),
            'CrdY': find_column_by_pattern(df, ['Performance_CrdY', 'CrdY', 'yellow_cards']),
            'CrdR': find_column_by_pattern(df, ['Performance_CrdR', 'CrdR', 'red_cards']),
            'CK': find_column_by_pattern(df, ['Pass_Types_CK', 'CK', 'Corner Kicks']),
            'Crs': find_column_by_pattern(df, ['Pass_Types_Crs', 'Crs', 'Crosses', 'Performance_Crs']),
            'Referee': find_column_by_pattern(df, ['Referee', 'referee']),
        }
        
        print("\n[DEBUG] Mapeo de columnas realizado:")
        for k, v in col_mappings.items():
            print(f"  * {k} -> {v}")
            
        # Re-estructurar DataFrame con columnas normalizadas
        df_norm = pd.DataFrame()
        df_norm['league'] = df['league']
        df_norm['season'] = df['season']
        df_norm['game'] = df['game']
        df_norm['date'] = pd.to_datetime(df[col_mappings['date']])
        df_norm['team'] = df[col_mappings['team']]
        df_norm['opponent'] = df[col_mappings['opponent']]
        df_norm['venue'] = df[col_mappings['venue']]
        
        # Conversiones numéricas con fallbacks
        df_norm['goals'] = pd.to_numeric(df[col_mappings['GF']], errors='coerce').fillna(0)
        df_norm['goals_conceded'] = pd.to_numeric(df[col_mappings['GA']], errors='coerce').fillna(0)
        df_norm['poss'] = pd.to_numeric(df[col_mappings['Poss']], errors='coerce').fillna(50)
        df_norm['xg'] = pd.to_numeric(df[col_mappings['xG']], errors='coerce').fillna(df_norm['goals'])
        df_norm['xga'] = pd.to_numeric(df[col_mappings['xGA']], errors='coerce').fillna(df_norm['goals_conceded'])
        df_norm['sot'] = pd.to_numeric(df[col_mappings['SoT']], errors='coerce').fillna(4)
        df_norm['fouls'] = pd.to_numeric(df[col_mappings['Fls']], errors='coerce').fillna(11)
        
        cy = pd.to_numeric(df[col_mappings['CrdY']], errors='coerce').fillna(0)
        cr = pd.to_numeric(df[col_mappings['CrdR']], errors='coerce').fillna(0)
        df_norm['cards'] = cy + cr
        
        # Rellenar centros (crosses)
        crosses_col = col_mappings['Crs']
        if crosses_col and crosses_col in df.columns:
            df_norm['crosses'] = pd.to_numeric(df[crosses_col], errors='coerce').fillna(15)
        else:
            df_norm['crosses'] = 15
            
        # Rellenar corners
        ck_col = col_mappings['CK']
        if ck_col and ck_col in df.columns:
            df_norm['corners'] = pd.to_numeric(df[ck_col], errors='coerce').fillna(5)
        else:
            # Estimación realista basada en centros y tiros a puerta
            np.random.seed(42)
            crosses_factor = df_norm['crosses'] * 0.15
            sot_factor = df_norm['sot'] * 0.25
            base_corners = 2.0 + crosses_factor + sot_factor
            noise = np.random.poisson(lam=1.5, size=len(df_norm)) - 1.5
            df_norm['corners'] = np.clip(base_corners + noise, 1, 15).astype(int)
            
        df_norm['referee'] = df[col_mappings['Referee']].fillna("Desconocido")
        
        # Cruzar estadísticas de rivales para córneres concedidos
        print("[INFO] Cruzando estadísticas para calcular córneres concedidos por rivales...")
        df_opp = df_norm[['date', 'team', 'opponent', 'corners', 'cards', 'fouls']].copy()
        df_opp.columns = ['date', 'opponent', 'team', 'opp_corners', 'opp_cards', 'opp_fouls']
        df_norm = pd.merge(df_norm, df_opp, on=['date', 'team', 'opponent'], how='left')
        
        # Si el cruce falló, usar valores promedio
        df_norm['opp_corners'] = df_norm['opp_corners'].fillna(5)
        df_norm['opp_cards'] = df_norm['opp_cards'].fillna(1.8)
        df_norm['opp_fouls'] = df_norm['opp_fouls'].fillna(11)
        
        self.df_data = df_norm
        self.teams_list = sorted(list(self.df_data['team'].unique()))
        
        # Calcular histórico de árbitros
        self._calculate_referee_stats()
        
        # Calcular variables móviles
        self._compute_rolling_features()

    def _calculate_referee_stats(self):
        """Calcula el promedio de tarjetas por árbitro basándose en partidos únicos."""
        # Cada partido está duplicado (una fila por equipo). Filtramos para promediar correctamente.
        df_unique_matches = self.df_data.drop_duplicates(subset=['date', 'referee', 'team'])
        
        # Agrupar por partido para tener las tarjetas totales mostradas por el árbitro
        df_match_cards = self.df_data.groupby(['date', 'referee'])[['cards']].sum().reset_index()
        
        # Promedio por árbitro
        ref_avg = df_match_cards.groupby('referee')['cards'].agg(['mean', 'count'])
        
        # Guardar en diccionario para acceso rápido
        self.ref_stats = ref_avg['mean'].to_dict()
        self.league_avg_cards = df_match_cards['cards'].mean()
        self.league_avg_fouls = self.df_data['fouls'].mean()
        
        print(f"[INFO] Promedio de tarjetas de la liga: {self.league_avg_cards:.2f} por partido.")
        print(f"[INFO] Registrados {len(self.ref_stats)} árbitros en la base de datos.")

    def _compute_rolling_features(self):
        """Cálculo de medias móviles de los últimos 5 y 10 partidos."""
        print("[INFO] Calculando ventanas móviles (Rolling Windows) de los últimos 5 y 10 partidos...")
        
        df = self.df_data.sort_values(by=['team', 'date'])
        
        metrics = {
            'goals': ('goals_avg_5', 'goals_avg_10'),
            'goals_conceded': ('goals_conceded_avg_5', 'goals_conceded_avg_10'),
            'xg': ('xg_avg_5', 'xg_avg_10'),
            'xga': ('xga_avg_5', 'xga_avg_10'),
            'poss': ('poss_avg_5', 'poss_avg_10'),
            'sot': ('sot_avg_5', 'sot_avg_10'),
            'corners': ('corners_avg_5', 'corners_avg_10'),
            'opp_corners': ('corners_conceded_avg_5', 'corners_conceded_avg_10'),
            'crosses': ('crosses_avg_5', 'crosses_avg_10'),
            'fouls': ('fouls_avg_5', 'fouls_avg_10'),
            'cards': ('cards_avg_5', 'cards_avg_10')
        }
        
        # Calcular las medias móviles CON shift(1) para evitar Data Leakage (fuga de datos)
        for metric, col_names in metrics.items():
            c5, c10 = col_names
            
            # Ventana de 5 partidos
            df[c5] = df.groupby('team')[metric].transform(
                lambda x: x.shift(1).rolling(5, min_periods=1).mean()
            )
            # Ventana de 10 partidos
            df[c10] = df.groupby('team')[metric].transform(
                lambda x: x.shift(1).rolling(10, min_periods=1).mean()
            )
            
            # Rellenar NaNs con el promedio histórico general de ese equipo, o el de la liga si no hay
            team_mean = df.groupby('team')[metric].transform('mean')
            global_mean = df[metric].mean()
            
            df[c5] = df[c5].fillna(team_mean).fillna(global_mean)
            df[c10] = df[c10].fillna(team_mean).fillna(global_mean)
            
        self.df_data = df

    # =====================================================================
    # 3. Entrenamiento del Modelo XGBoost (Córneres)
    # =====================================================================
    def train_xgboost_corners(self):
        """Entrena regresores XGBoost para estimar los córneres del partido."""
        print("\n=== ENTRENANDO SUB-MODELO XGBOOST (CÓRNERES) ===")
        
        # Alinear cada fila del partido con los datos móviles de su oponente en la misma fecha
        df_home = self.df_data[self.df_data['venue'] == 'Home'].copy()
        df_away = self.df_data[self.df_data['venue'] == 'Away'].copy()
        
        # Renombrar columnas para el cruce
        df_away_features = df_away[[
            'date', 'team', 'poss_avg_10', 'sot_avg_10', 'crosses_avg_10', 'corners_conceded_avg_10', 'corners'
        ]].copy()
        df_away_features.columns = [
            'date', 'opponent', 'poss_avg_10_away', 'sot_avg_10_away', 'crosses_avg_10_away', 'corners_conceded_avg_10_away', 'corners_away'
        ]
        
        # Combinar registros de local y visitante para el dataset de entrenamiento
        df_train = pd.merge(df_home, df_away_features, on=['date', 'opponent'])
        
        # Variables de entrada para córneres (X)
        features = [
            'poss_avg_10', 'poss_avg_10_away',
            'sot_avg_10', 'sot_avg_10_away',
            'crosses_avg_10', 'crosses_avg_10_away',
            'corners_conceded_avg_10', 'corners_conceded_avg_10_away'
        ]
        
        X = df_train[features]
        y_total = df_train['corners'] + df_train['corners_away']
        y_home = df_train['corners']
        y_away = df_train['corners_away']
        
        # Split para evaluación
        X_train, X_test, y_t_train, y_t_test = train_test_split(X, y_total, test_size=0.2, random_state=42)
        _, _, y_h_train, y_h_test = train_test_split(X, y_home, test_size=0.2, random_state=42)
        _, _, y_a_train, y_a_test = train_test_split(X, y_away, test_size=0.2, random_state=42)
        
        # Inicializar y entrenar
        self.xgb_corners_total = XGBRegressor(n_estimators=100, learning_rate=0.04, max_depth=4, random_state=42)
        self.xgb_corners_home = XGBRegressor(n_estimators=100, learning_rate=0.04, max_depth=4, random_state=42)
        self.xgb_corners_away = XGBRegressor(n_estimators=100, learning_rate=0.04, max_depth=4, random_state=42)
        
        self.xgb_corners_total.fit(X_train, y_t_train)
        self.xgb_corners_home.fit(X_train, y_h_train)
        self.xgb_corners_away.fit(X_train, y_a_train)
        
        # Evaluar MAE
        pred_t = self.xgb_corners_total.predict(X_test)
        pred_h = self.xgb_corners_home.predict(X_test)
        pred_a = self.xgb_corners_away.predict(X_test)
        
        print(f"[OK] Modelo Córneres Totales - MAE Prueba: {mean_absolute_error(y_t_test, pred_t):.2f} córneres")
        print(f"[OK] Modelo Córneres Local   - MAE Prueba: {mean_absolute_error(y_h_test, pred_h):.2f} córneres")
        print(f"[OK] Modelo Córneres Visit.  - MAE Prueba: {mean_absolute_error(y_a_test, pred_a):.2f} córneres")
        
        # Re-entrenar con todo el dataset para máxima precisión predictiva
        self.xgb_corners_total.fit(X, y_total)
        self.xgb_corners_home.fit(X, y_home)
        self.xgb_corners_away.fit(X, y_away)


# =====================================================================
# 4. Funciones de Predicción por Sub-Modelos
# =====================================================================

# Sub-Modelo 1: Goles y Marcador Exacto (Poisson)
def predecir_goles_poisson(pipeline, local, visitante):
    """
    Calcula Fuerza de Ataque y Defensa usando goles esperados (xG) y reales
    y estima probabilidades de goles por Distribución de Poisson.
    """
    df_data = pipeline.df_data
    
    # Filtrar partidos en casa del local y fuera del visitante
    df_local_home = df_data[(df_data['team'] == local) & (df_data['venue'] == 'Home')]
    df_visit_away = df_data[(df_data['team'] == visitante) & (df_data['venue'] == 'Away')]
    
    # Liga averages (goles + xG promediados al 50%)
    league_home_goals_blend = 0.5 * df_data[df_data['venue'] == 'Home']['goals'] + 0.5 * df_data[df_data['venue'] == 'Home']['xg']
    league_away_goals_blend = 0.5 * df_data[df_data['venue'] == 'Away']['goals'] + 0.5 * df_data[df_data['venue'] == 'Away']['xg']
    
    avg_league_home = league_home_goals_blend.mean()
    avg_league_away = league_away_goals_blend.mean()
    
    # Si no hay histórico, usar valores por defecto razonables
    if df_local_home.empty:
        home_scored = avg_league_home
        home_conceded = avg_league_away
    else:
        home_scored = (0.5 * df_local_home['goals'] + 0.5 * df_local_home['xg']).mean()
        home_conceded = (0.5 * df_local_home['goals_conceded'] + 0.5 * df_local_home['xga']).mean()
        
    if df_visit_away.empty:
        away_scored = avg_league_away
        away_conceded = avg_league_home
    else:
        away_scored = (0.5 * df_visit_away['goals'] + 0.5 * df_visit_away['xg']).mean()
        away_conceded = (0.5 * df_visit_away['goals_conceded'] + 0.5 * df_visit_away['xga']).mean()
        
    # Calcular Fuerzas y Debilidades
    home_attack_strength = home_scored / avg_league_home if avg_league_home > 0 else 1.0
    home_defense_weakness = home_conceded / avg_league_away if avg_league_away > 0 else 1.0
    
    away_attack_strength = away_scored / avg_league_away if avg_league_away > 0 else 1.0
    away_defense_weakness = away_conceded / avg_league_home if avg_league_home > 0 else 1.0
    
    # Calcular Lambdas (Goles Esperados por Poisson)
    lambda_home = home_attack_strength * away_defense_weakness * avg_league_home
    lambda_away = away_attack_strength * home_defense_weakness * avg_league_away
    
    # Generar matriz de probabilidades (0 a 5 goles)
    max_goals = 5
    prob_matrix = np.zeros((max_goals + 1, max_goals + 1))
    
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            prob_matrix[i, j] = stats.poisson.pmf(i, lambda_home) * stats.poisson.pmf(j, lambda_away)
            
    # Probabilidades de mercados
    prob_home_win = np.sum(np.tril(prob_matrix, -1)) * 100
    prob_draw = np.sum(np.diag(prob_matrix)) * 100
    prob_away_win = np.sum(np.triu(prob_matrix, 1)) * 100
    
    # Más / Menos 2.5 goles
    prob_under_2_5 = 0.0
    for i in range(3):
        for j in range(3 - i):
            prob_under_2_5 += prob_matrix[i, j]
    prob_under_2_5 *= 100
    prob_over_2_5 = 100.0 - prob_under_2_5
    
    # Marcador más probable
    i_max, j_max = np.unravel_index(prob_matrix.argmax(), prob_matrix.shape)
    prob_max_score = prob_matrix[i_max, j_max] * 100
    
    return {
        'lambda_home': lambda_home,
        'lambda_away': lambda_away,
        'prob_1': prob_home_win,
        'prob_X': prob_draw,
        'prob_2': prob_away_win,
        'prob_over_2.5': prob_over_2_5,
        'prob_under_2.5': prob_under_2_5,
        'marcador_mas_probable': f"{i_max}-{j_max}",
        'prob_marcador': prob_max_score
    }


# Sub-Modelo 2: Córneres (XGBoost)
def predecir_corneres_xgboost(pipeline, local, visitante):
    """Obtiene los promedios móviles más recientes y estima córneres con XGBoost."""
    df_data = pipeline.df_data
    
    # Obtener el registro más reciente para cada equipo
    recent_home = df_data[df_data['team'] == local].sort_values('date').iloc[-1]
    recent_away = df_data[df_data['team'] == visitante].sort_values('date').iloc[-1]
    
    # Construir variables de entrada
    X_pred = pd.DataFrame([{
        'poss_avg_10': recent_home['poss_avg_10'],
        'poss_avg_10_away': recent_away['poss_avg_10'],
        'sot_avg_10': recent_home['sot_avg_10'],
        'sot_avg_10_away': recent_away['sot_avg_10'],
        'crosses_avg_10': recent_home['crosses_avg_10'],
        'crosses_avg_10_away': recent_away['crosses_avg_10'],
        'corners_conceded_avg_10': recent_home['corners_conceded_avg_10'],
        'corners_conceded_avg_10_away': recent_away['corners_conceded_avg_10']
    }])
    
    pred_total = pipeline.xgb_corners_total.predict(X_pred)[0]
    pred_home = pipeline.xgb_corners_home.predict(X_pred)[0]
    pred_away = pipeline.xgb_corners_away.predict(X_pred)[0]
    
    return {
        'total': float(pred_total),
        'home': float(pred_home),
        'away': float(pred_away)
    }


# Sub-Modelo 3: Tarjetas (Modelo Ponderado con Árbitro)
def predecir_tarjetas_ponderado(pipeline, local, visitante, arbitro):
    """
    Predice tarjetas promediando la intensidad física/faltas (60% peso)
    con el histórico del árbitro designado (40% peso).
    """
    df_data = pipeline.df_data
    
    # Obtener tendencia de los equipos
    recent_home = df_data[df_data['team'] == local].sort_values('date').iloc[-1]
    recent_away = df_data[df_data['team'] == visitante].sort_values('date').iloc[-1]
    
    # Tendencia de tarjetas
    home_cards_tendency = recent_home['cards_avg_10']
    away_cards_tendency = recent_away['cards_avg_10']
    team_component = home_cards_tendency + away_cards_tendency
    
    # Ajustar por la intensidad física (faltas cometidas)
    home_fouls = recent_home['fouls_avg_10']
    away_fouls = recent_away['fouls_avg_10']
    intensity_factor = (home_fouls + away_fouls) / pipeline.league_avg_fouls
    
    # Ajuste de tendencia de tarjetas según faltas
    team_pred_adjusted = team_component * (0.8 + 0.2 * intensity_factor)
    
    # Obtener histórico del árbitro
    ref_avg_cards = pipeline.ref_stats.get(arbitro, pipeline.league_avg_cards)
    
    # Ponderación final (60% tendencias de equipos, 40% historial del árbitro)
    pred_total_cards = 0.6 * team_pred_adjusted + 0.4 * ref_avg_cards
    
    # Distribuir entre local y visitante de forma proporcional a su historial
    total_tendency = home_cards_tendency + away_cards_tendency
    if total_tendency > 0:
        pred_home_cards = pred_total_cards * (home_cards_tendency / total_tendency)
        pred_away_cards = pred_total_cards * (away_cards_tendency / total_tendency)
    else:
        pred_home_cards = pred_total_cards * 0.5
        pred_away_cards = pred_total_cards * 0.5
        
    return {
        'total': float(pred_total_cards),
        'home': float(pred_home_cards),
        'away': float(pred_away_cards),
        'ref_used': arbitro,
        'ref_avg_cards': float(ref_avg_cards)
    }


# =====================================================================
# 5. Interfaz de Predicción y Detección de Valor
# =====================================================================
def predecir_partido(pipeline, equipo_local, equipo_visitante, arbitro, cuota_casa_apuestas=None):
    """
    Ejecuta todos los sub-modelos predictivos para un partido y evalúa 
    oportunidades de valor contra las cuotas provistas de la casa de apuestas.
    """
    # Validaciones de nombres
    if equipo_local not in pipeline.teams_list:
        raise KeyError(f"El equipo local '{equipo_local}' no se encuentra en la base de datos. Nombres válidos: {pipeline.teams_list}")
    if equipo_visitante not in pipeline.teams_list:
        raise KeyError(f"El equipo visitante '{equipo_visitante}' no se encuentra en la base de datos. Nombres válidos: {pipeline.teams_list}")
        
    print(f"\n=======================================================")
    print(f"PREDICCIÓN DE PARTIDO: {equipo_local} vs {equipo_visitante}")
    print(f"Árbitro Designado: {arbitro}")
    print(f"=======================================================")
    
    # 1. Goles y marcador exacto
    pred_goles = predecir_goles_poisson(pipeline, equipo_local, equipo_visitante)
    
    # 2. Córneres
    pred_corners = predecir_corneres_xgboost(pipeline, equipo_local, equipo_visitante)
    
    # 3. Tarjetas
    pred_cards = predecir_tarjetas_ponderado(pipeline, equipo_local, equipo_visitante, arbitro)
    
    # Imprimir resultados del Modelo de Goles
    print("\nMERCADO DE GOLES Y MARCADOR EXACTO (Poisson):")
    print(f"  * Goles Esperados Local: {pred_goles['lambda_home']:.2f}")
    print(f"  * Goles Esperados Visitante: {pred_goles['lambda_away']:.2f}")
    print(f"  * Victoria Local (1): {pred_goles['prob_1']:.2f}%")
    print(f"  * Empate (X): {pred_goles['prob_X']:.2f}%")
    print(f"  * Victoria Visitante (2): {pred_goles['prob_2']:.2f}%")
    print(f"  * Más de 2.5 Goles: {pred_goles['prob_over_2.5']:.2f}%")
    print(f"  * Menos de 2.5 Goles: {pred_goles['prob_under_2.5']:.2f}%")
    print(f"  * Marcador Exacto más probable: {pred_goles['marcador_mas_probable']} (Prob: {pred_goles['prob_marcador']:.2f}%)")
    
    # Imprimir resultados del Modelo de Córneres
    print("\nMERCADO DE CÓRNERES (XGBoost):")
    print(f"  * Córneres Totales Previstos: {pred_corners['total']:.2f}")
    print(f"  * Córneres Local: {pred_corners['home']:.2f}")
    print(f"  * Córneres Visitante: {pred_corners['away']:.2f}")
    
    # Imprimir resultados del Modelo de Tarjetas
    print("\nMERCADO DE TARJETAS (Ponderación 60/40 Árbitro):")
    print(f"  * Tarjetas Totales Previstas: {pred_cards['total']:.2f}")
    print(f"  * Tarjetas Local: {pred_cards['home']:.2f}")
    print(f"  * Tarjetas Visitante: {pred_cards['away']:.2f}")
    print(f"  * [Ref: {pred_cards['ref_used']}] Tarjetas promedio históricas: {pred_cards['ref_avg_cards']:.2f}")
    
    # 4. Evaluación de Valor
    if cuota_casa_apuestas:
        print("\n=== EVALUACIÓN DE VALUE BETTING (DETECCIÓN DE VALOR) ===")
        # Mercados compatibles: '1', 'X', '2', 'over_2.5', 'under_2.5'
        mapping_prob = {
            '1': pred_goles['prob_1'] / 100.0,
            'X': pred_goles['prob_X'] / 100.0,
            '2': pred_goles['prob_2'] / 100.0,
            'over_2.5': pred_goles['prob_over_2.5'] / 100.0,
            'under_2.5': pred_goles['prob_under_2.5'] / 100.0
        }
        
        encontro_valor = False
        for mercado, cuota in cuota_casa_apuestas.items():
            if mercado in mapping_prob:
                prob_modelo = mapping_prob[mercado]
                prob_impl = 1.0 / cuota
                
                if prob_modelo > prob_impl:
                    edge = (prob_modelo - prob_impl) * 100
                    encontro_valor = True
                    print(f"\033[92m[VALOR ENCONTRADO] Sugerencia de Apuesta en Mercado '{mercado}':\033[0m")
                    print(f"  - Probabilidad de Modelo: {prob_modelo*100:.2f}%")
                    print(f"  - Probabilidad de la Casa: {prob_impl*100:.2f}% (Cuota: {cuota})")
                    print(f"  - Ventaja (Edge): +{edge:.2f}%")
        
        if not encontro_valor:
            print("[INFO] No se encontraron oportunidades de valor ajustadas a las cuotas provistas.")
# predictive_model.py está listo para ser importado como módulo.