import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

st.set_page_config(
    page_title='SentinelAI — Orbital Risk Predictor',
    page_icon='🛰️',
    layout='wide'
)

@st.cache_resource
def carregar_modelos():
    rf       = joblib.load('model_rf.pkl')
    xgb      = joblib.load('model_xgb.pkl')
    scaler   = joblib.load('scaler.pkl')
    features = joblib.load('features.pkl')
    return rf, xgb, scaler, features

@st.cache_data
def carregar_dados():
    return pd.read_csv('dados_orbitais.csv')
  
rf, xgb, scaler, FEATURES = carregar_modelos()
df = carregar_dados()

st.title('🛰️ SentinelAI — Orbital Risk Predictor')
st.markdown(
    'Previsão de **risco de colisão orbital** usando parâmetros TLE reais. '
    'Modelos treinados com dados do **CelesTrak** — '
    '[ODS 9: Indústria, Inovação e Infraestrutura](https://sdgs.un.org/goals/goal9)'
)
st.divider()

# Inicializar session_state na primeira execução
if 'mean_motion' not in st.session_state:
    st.session_state['mean_motion']      = 14.5
    st.session_state['eccentricity']     = 0.001
    st.session_state['inclination']      = 53.0
    st.session_state['bstar']            = 0.0001
    st.session_state['mean_motion_dot']  = 0.00001

with st.sidebar:
    st.header('⚙️ Configurações')

    modelo_escolhido = st.selectbox(
        'Modelo preditivo',
        ['XGBoost (recomendado)', 'Random Forest'],
        help='XGBoost teve F1-macro ligeiramente superior (98.9% vs 98.7%)'
    )
    modelo = xgb if 'XGBoost' in modelo_escolhido else rf

    st.divider()
    st.subheader('📡 Parâmetros orbitais')
    st.caption('Insira os parâmetros do objeto orbital para prever o nível de risco.')

    # Botão exemplo aleatório — preenche session_state e reroda
    if st.button('🎲 Exemplo aleatório do dataset', use_container_width=True):
        sample = df.sample(1).iloc[0]
        st.session_state['mean_motion']     = float(sample['MEAN_MOTION'])
        st.session_state['eccentricity']    = float(sample['ECCENTRICITY'])
        st.session_state['inclination']     = float(sample['INCLINATION'])
        st.session_state['bstar']           = float(sample['BSTAR'])
        st.session_state['mean_motion_dot'] = float(sample['MEAN_MOTION_DOT'])
        st.session_state['objeto_nome']     = sample['OBJECT_NAME']
        st.rerun()

    mean_motion = st.number_input(
        'MEAN_MOTION (rev/dia)',
        min_value=0.5, max_value=17.0,
        value=st.session_state['mean_motion'],
        step=0.01,
        help='Número de revoluções completas por dia'
    )
    eccentricity = st.number_input(
        'ECCENTRICITY',
        min_value=0.0, max_value=0.99,
        value=st.session_state['eccentricity'],
        step=0.001, format='%.4f',
        help='0 = órbita circular | 1 = órbita parabólica'
    )
    inclination = st.number_input(
        'INCLINATION (graus)',
        min_value=0.0, max_value=180.0,
        value=st.session_state['inclination'],
        step=0.1,
        help='Ângulo entre o plano orbital e o equador terrestre'
    )
    bstar = st.number_input(
        'BSTAR (arrasto balístico)',
        min_value=-0.1, max_value=0.1,
        value=st.session_state['bstar'],
        step=0.00001, format='%.6f',
        help='Coeficiente de arrasto — quanto maior, mais instável a órbita'
    )
    mean_motion_dot = st.number_input(
        'MEAN_MOTION_DOT',
        min_value=-0.001, max_value=0.001,
        value=st.session_state['mean_motion_dot'],
        step=0.000001, format='%.7f',
        help='Taxa de variação do movimento médio — positivo = órbita decaindo'
    )

    # Mostrar nome do objeto se veio de exemplo aleatório
    if 'objeto_nome' in st.session_state:
        st.info(f"📌 {st.session_state['objeto_nome']}")

# ── Calcular features derivadas a partir dos inputs ────────────────
MU      = 398600.4418
R_TERRA = 6371.0

n_rad_s       = mean_motion * 2 * np.pi / 86400
semi_eixo     = (MU / (n_rad_s ** 2)) ** (1/3)
altitude_media = semi_eixo - R_TERRA
perigeu        = semi_eixo * (1 - eccentricity) - R_TERRA
apogeu         = semi_eixo * (1 + eccentricity) - R_TERRA
periodo        = 1440 / mean_motion

# Valores fixos para features menos críticas (mediana do dataset)
ra_asc_node    = float(df['RA_OF_ASC_NODE'].median())
arg_pericenter = float(df['ARG_OF_PERICENTER'].median())
mean_anomaly   = float(df['MEAN_ANOMALY'].median())
mean_motion_ddot = 0
rev_at_epoch   = int(df['REV_AT_EPOCH'].median())
idade_tle      = 0

input_dict = {
    'MEAN_MOTION':       mean_motion,
    'ECCENTRICITY':      eccentricity,
    'INCLINATION':       inclination,
    'RA_OF_ASC_NODE':    ra_asc_node,
    'ARG_OF_PERICENTER': arg_pericenter,
    'MEAN_ANOMALY':      mean_anomaly,
    'BSTAR':             bstar,
    'MEAN_MOTION_DOT':   mean_motion_dot,
    'MEAN_MOTION_DDOT':  mean_motion_ddot,
    'REV_AT_EPOCH':      rev_at_epoch,
    'PERIODO_MIN':       periodo,
    'SEMI_EIXO_KM':      semi_eixo,
    'ALTITUDE_MEDIA_KM': altitude_media,
    'PERIGEU_KM':        perigeu,
    'APOGEU_KM':         apogeu,
    'IDADE_TLE_DIAS':    idade_tle,
}

X_input = pd.DataFrame([input_dict])[FEATURES]
X_scaled = scaler.transform(X_input)

pred_idx  = modelo.predict(X_scaled)[0]
pred_proba = modelo.predict_proba(X_scaled)[0]
CLASSES   = ['BAIXO', 'MEDIO', 'ALTO']
pred_label = CLASSES[pred_idx]

COR_RISCO = {'BAIXO': '#1D9E75', 'MEDIO': '#EF9F27', 'ALTO': '#E24B4A'}
EMOJI_RISCO = {'BAIXO': '🟢', 'MEDIO': '🟡', 'ALTO': '🔴'}

col1, col2, col3 = st.columns([1.2, 1, 1])

with col1:
    st.markdown(
        f"""
        <div style="background:{COR_RISCO[pred_label]}22;
                    border:2px solid {COR_RISCO[pred_label]};
                    border-radius:12px; padding:1.5rem; text-align:center">
            <p style="font-size:14px; color:gray; margin:0">Nível de risco previsto</p>
            <p style="font-size:48px; margin:4px 0">{EMOJI_RISCO[pred_label]}</p>
            <p style="font-size:32px; font-weight:700;
                      color:{COR_RISCO[pred_label]}; margin:0">{pred_label}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.subheader('📊 Probabilidades')
    for i, (classe, prob) in enumerate(zip(CLASSES, pred_proba)):
        st.metric(f'{EMOJI_RISCO[classe]} {classe}', f'{prob:.1%}')

with col3:
    st.subheader('🌍 Parâmetros calculados')
    st.metric('Altitude média',  f'{altitude_media:.0f} km')
    st.metric('Perigeu',         f'{perigeu:.0f} km')
    st.metric('Apogeu',          f'{apogeu:.0f} km')
    st.metric('Período orbital', f'{periodo:.1f} min')


st.divider()
st.subheader('🔍 Interpretabilidade — SHAP')
st.caption('Por que o modelo chegou nessa previsão? Quais features mais influenciaram?')

with st.spinner('Calculando SHAP...'):
    explainer   = shap.TreeExplainer(modelo)
    shap_values = explainer.shap_values(pd.DataFrame(X_scaled, columns=FEATURES))

    if isinstance(shap_values, list):
        # Random Forest: lista de arrays por classe
        sv = shap_values[pred_idx][0]
    else:
        # XGBoost: array (n_samples, n_features, n_classes)
        sv = shap_values[0, :, pred_idx]

    # Top 10 features por valor absoluto
    indices_ord = np.argsort(np.abs(sv))[-10:]
    valores     = [sv[i] for i in indices_ord]
    labels      = [FEATURES[i] for i in indices_ord]

    # Vermelho = empurra para ALTO risco | Azul = empurra para BAIXO risco
    # O sinal do SHAP indica direção em relação à classe prevista.
    # Para deixar intuitivo: positivo na classe ALTO = aumenta risco (vermelho)
    #                        positivo nas classes BAIXO/MEDIO = reduz risco relativo
    if pred_label == 'ALTO':
        cores_shap = ['#E24B4A' if v > 0 else '#378ADD' for v in valores]
        legenda = '🔴 Vermelho = aumenta risco de colisão | 🔵 Azul = reduz risco'
    elif pred_label == 'BAIXO':
        cores_shap = ['#378ADD' if v > 0 else '#E24B4A' for v in valores]
        legenda = '🔵 Azul = confirma baixo risco | 🔴 Vermelho = fator que aumentaria o risco'
    else:  # MEDIO
        cores_shap = ['#EF9F27' if v > 0 else '#378ADD' for v in valores]
        legenda = '🟡 Laranja = empurra para risco médio | 🔵 Azul = empurra para baixo'

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.barh(labels, valores, color=cores_shap)
    ax.axvline(0, color='gray', linewidth=0.8)
    ax.set_xlabel('SHAP value (impacto na previsão)')
    ax.set_title(f'Top 10 features — previsão: {pred_label}', fontsize=12)
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

st.caption(legenda)


st.divider()
st.subheader('📋 Explorar o dataset')

col_a, col_b = st.columns(2)

with col_a:
    filtro_risco = st.multiselect(
        'Filtrar por nível de risco',
        ['BAIXO', 'MEDIO', 'ALTO'],
        default=['BAIXO', 'MEDIO', 'ALTO']
    )

with col_b:
    filtro_grupo = st.multiselect(
        'Filtrar por grupo',
        df['GRUPO'].unique().tolist(),
        default=df['GRUPO'].unique().tolist()
    )

df_filtrado = df[
    df['NIVEL_RISCO'].isin(filtro_risco) &
    df['GRUPO'].isin(filtro_grupo)
]

st.dataframe(
    df_filtrado[['OBJECT_NAME','GRUPO','NIVEL_RISCO',
                 'PERIGEU_KM','APOGEU_KM','ECCENTRICITY',
                 'BSTAR','MEAN_MOTION_DOT','ALTITUDE_MEDIA_KM']].round(4),
    use_container_width=True,
    height=300
)
st.caption(f'{len(df_filtrado):,} objetos exibidos de {len(df):,} total')


st.divider()
st.markdown(
    '<p style="text-align:center; color:gray; font-size:12px">'
    '🛰️ <strong>SentinelAI</strong> — Orbital Risk Predictor · '
    'Dados: CelesTrak GP API · '
    'Modelos: XGBoost + Random Forest · '
    'Interpretabilidade: SHAP · '
    'ODS 9 — Indústria, Inovação e Infraestrutura</p>',
    unsafe_allow_html=True
)