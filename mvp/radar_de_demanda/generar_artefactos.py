"""
Radar de Demanda · Data League 2026 · Reto 2
------------------------------------------------
Genera los archivos que usa el MVP (app.py y radar_de_demanda.html).

Reproduce EXACTAMENTE los dos modelos del equipo:
  * v3      -> codigo4.py      (LR + RF + HGB + LightGBM + XGBoost, pesos por mes)
  * propio  -> codAlx7.ipynb   (75 % HGB + 25 % LR, pesos por mes)
  * final   -> 0.5 * v3 + 0.5 * propio  (= version_codigo_final.csv)

Como el promedio es lineal, promediar por perfil la probabilidad final de cada
cliente da la misma TASA_ESTIMADA que se subió a Kaggle.

Uso (con los CSV en la misma carpeta o en datos/):
    python generar_artefactos.py
Salida: carpeta artefactos/
"""
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   OrdinalEncoder, RobustScaler, StandardScaler)

warnings.filterwarnings("ignore")
try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

HACER_OOT_COMPLETO = True   # valida también el ensamble final (v3 + propio) en agosto
OUT = "artefactos"
os.makedirs(OUT, exist_ok=True)
t0 = time.time()


def ruta(nombre):
    for d in ("", "datos/", "DATOS/", "../datos/"):
        if os.path.exists(d + nombre):
            return d + nombre
    raise FileNotFoundError(f"No encuentro {nombre}")


def log(msg):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- 1. datos
train = pd.read_csv(ruta("entrenamiento.csv"))
test = pd.read_csv(ruta("prueba.csv"))
mapa = pd.read_csv(ruta("mapa_perfiles_reto2.csv"))
plantilla = pd.read_csv(ruta("plantilla_envio_reto2.csv"))
log(f"Datos: train {train.shape}, test {test.shape}, mapa {mapa.shape}")
print("LightGBM:", HAS_LGBM, "| XGBoost:", HAS_XGB)


def asignar_perfil(df):
    avance = df["AVANCE_CUO_TOT"].fillna(30.0)
    b_avance = np.select([avance < 25, avance < 45, avance < 65], [0, 1, 2], default=3)
    sow = df["SOW_ENT"].fillna(0.0)
    b_sow = np.select([sow < 25, sow < 50, sow < 75, sow < 100], [0, 1, 2, 3], default=4)
    return pd.Series(5 * b_avance + b_sow + 1, index=df.index).map(lambda x: f"P{x:02d}")


train["ID_PERFIL"] = asignar_perfil(train)
test = test.merge(mapa[["ID_REGISTRO", "ID_PERFIL"]], on="ID_REGISTRO", how="left")

MAPA_SBS = {"Normal": 0, "CPP": 1, "Deficiente": 2, "Dudoso": 3, "Pérdida": 4, "Perdida": 4}
PESOS_FECHA = {"2025-05-31": 0.90, "2025-06-30": 1.00, "2025-07-31": 0.35, "2025-08-31": 1.20}


# ======================================================= 2. MODELO v3 (codigo4)
def features_v3(df):
    X = df.copy()
    X["FLAG_AVANCE_NEG"] = (X["AVANCE_MONTO_MAX"] < 0).astype(int)
    X["SIN_HISTORIAL_ENT"] = X["ANTIGUEDAD_PRIMER_DESEM_ENT"].isnull().astype(int)
    X["SIN_INGRESO"] = X["INGRESO"].isnull().astype(int)
    X["ES_EXCLUSIVO_BANCO"] = (X["SOW_ENT"] == 100).astype(int)
    X["SBS_ORDINAL"] = X["PEOR_CALIFICACION_RCC_ULT12M"].map(MAPA_SBS).fillna(-1)
    ing = X["INGRESO"].where(X["INGRESO"] > 0, np.nan)
    X["DEUDA_OTRAS_ENT"] = (X["SALCAP_TOT_RCC"] - X["SALDO_VIGENTE"]).clip(lower=0)
    X["RATIO_DEUDA_INGRESO"] = (X["SALCAP_TOT_RCC"] / ing).clip(upper=50.0)
    X["RATIO_CUOTA_INGRESO_EST"] = (X["SALDO_VIGENTE"] / (X["MESES_PENDIENTES_MAX"] + 1.0)) / ing
    X["DEUDA_POR_ENTIDAD"] = X["SALCAP_TOT_RCC"] / (X["NROENT_TOT_RCC"] + 1.0)
    X["PROP_ENT_CONSUMO_3M"] = X["NROENT_DIR_CONSUMO_RCC_3M"] / (X["NROENT_TOT_RCC"] + 1.0)
    X["FREQ_DESEM_MENSUAL"] = X["NRO_DESEMBOLSOS_ENT_ULT60M"] / (X["ANTIGUEDAD_PRIMER_DESEM_ENT"] + 1.0)
    X["RATIO_CUOTA_AVANCE"] = X["AVANCE_CUO_TOT"] / (X["PLAZO_PROM_MESES_ENT"] + 1.0)
    X["RATIO_PENDIENTE_PLAZO"] = X["MESES_PENDIENTES_MAX"] / (X["PLAZO_PROM_MESES_ENT"] + 1.0)
    X["INTER_AVANCE_SOW"] = X["AVANCE_CUO_TOT"] * X["SOW_ENT"]
    X["USO_TARJ_SOBRE_DEUDA"] = X["MTOUSO_TARJETA_RCC"] / (X["SALCAP_TOT_RCC"] + 1.0)
    X["CONSUMO_SOBRE_DEUDA"] = X["SALDO_CONSUMO_PROM_RCC_ULT3M"] / (X["SALCAP_TOT_RCC"] + 1.0)
    X["CONVENIO_SOBRE_DEUDA"] = X["SALDO_CONVENIO_PROM_RCC_ULT12M"] / (X["SALCAP_TOT_RCC"] + 1.0)
    X["SPREAD_TASA_ENT"] = X["TASA_MAX_ENT"] - X["TASA_MIN_ENT"]
    X["RATIO_TASA_ACTUAL_MAX"] = X["TASA_MAXIMA_ACTUAL_ENT"] / (X["TASA_MAX_ENT"] + 0.01)
    return X


def log1p_clip(X):
    return np.log1p(np.clip(X, 0, None))


def winsorize(Z):
    return np.clip(Z, -10.0, 10.0)


tr_v3, te_v3 = features_v3(train), features_v3(test)
EXCL = ["ID_REGISTRO", "FECHA", "TARGET", "ID_PERFIL"]
F_V3 = [c for c in tr_v3.columns if c not in EXCL]
CAT_V3 = tr_v3[F_V3].select_dtypes(include="object").columns.tolist()
NUM_V3 = [c for c in F_V3 if c not in CAT_V3]
LOG_V3 = [c for c in NUM_V3 if any(k in c for k in ["SALDO", "SALCAP", "MONTO", "MTOUSO", "INGRESO", "TICKET", "DEUDA"])
          and "RATIO" not in c and "ENTRE" not in c and "COEF_VAR" not in c]
RESTO_V3 = [c for c in NUM_V3 if c not in LOG_V3]


def prep_lineal_v3():
    return ColumnTransformer([
        ("log_num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("log", FunctionTransformer(log1p_clip, validate=False)),
                              ("rob", RobustScaler()), ("clip", FunctionTransformer(winsorize, validate=False)),
                              ("std", StandardScaler())]), LOG_V3),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("rob", RobustScaler()),
                          ("clip", FunctionTransformer(winsorize, validate=False)),
                          ("std", StandardScaler())]), RESTO_V3),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), CAT_V3)])


def prep_arbol_v3():
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_V3),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT_V3)])


def modelo_v3(df_tr, df_te):
    sw = df_tr["FECHA"].map(PESOS_FECHA).fillna(1.0).values
    y = df_tr["TARGET"]
    Xtr, Xte = df_tr[F_V3], df_te[F_V3]
    m = Pipeline([("prep", prep_lineal_v3()), ("clf", LogisticRegression(C=0.3, solver="lbfgs", max_iter=1000))])
    m.fit(Xtr, y, clf__sample_weight=sw); p_lr = m.predict_proba(Xte)[:, 1]
    m = Pipeline([("prep", prep_arbol_v3()), ("clf", HistGradientBoostingClassifier(
        learning_rate=0.04, max_iter=400, max_leaf_nodes=31, min_samples_leaf=100,
        l2_regularization=8.0, random_state=42))])
    m.fit(Xtr, y, clf__sample_weight=sw); p_hgb = m.predict_proba(Xte)[:, 1]
    m = Pipeline([("prep", prep_arbol_v3()), ("clf", RandomForestClassifier(
        n_estimators=250, max_depth=12, min_samples_leaf=80, max_features="sqrt", n_jobs=-1, random_state=42))])
    m.fit(Xtr, y, clf__sample_weight=sw); p_rf = m.predict_proba(Xte)[:, 1]
    if HAS_LGBM:
        m = Pipeline([("prep", prep_arbol_v3()), ("clf", LGBMClassifier(
            n_estimators=450, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=2.0, reg_lambda=8.0, random_state=42, verbose=-1))])
        m.fit(Xtr, y, clf__sample_weight=sw); p_lgb = m.predict_proba(Xte)[:, 1]
    else:
        p_lgb = p_hgb
    if HAS_XGB:
        m = Pipeline([("prep", prep_arbol_v3()), ("clf", XGBClassifier(
            n_estimators=400, learning_rate=0.03, max_depth=6, min_child_weight=80, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=2.0, reg_lambda=8.0, eval_metric="logloss", n_jobs=-1, random_state=42))])
        m.fit(Xtr, y, clf__sample_weight=sw); p_xgb = m.predict_proba(Xte)[:, 1]
    else:
        p_xgb = p_lgb
    return 0.20 * p_lr + 0.10 * p_rf + 0.25 * p_hgb + 0.30 * p_lgb + 0.15 * p_xgb


# ==================================================== 3. MODELO PROPIO (codAlx7)
def features_propio(df):
    X = features_v3(df)
    X["PROP_SALDO_BANCO"] = X["SALDO_VIGENTE"] / (X["SALCAP_TOT_RCC"] + 1.0)
    X["RATIO_CONSUMO_CONVENIO"] = X["SALDO_CONSUMO_PROM_RCC_ULT3M"] / (X["SALDO_CONVENIO_PROM_RCC_ULT12M"] + 1.0)
    X["DIF_TASA_ACTUAL_MIN"] = X["TASA_MAXIMA_ACTUAL_ENT"] - X["TASA_MIN_ENT"]
    # mismo orden de columnas que en codAlx7
    orden = list(df.columns) + ["FLAG_AVANCE_NEG", "SIN_HISTORIAL_ENT", "SIN_INGRESO", "ES_EXCLUSIVO_BANCO",
             "SBS_ORDINAL", "DEUDA_OTRAS_ENT", "PROP_SALDO_BANCO", "RATIO_DEUDA_INGRESO", "RATIO_CUOTA_INGRESO_EST",
             "DEUDA_POR_ENTIDAD", "PROP_ENT_CONSUMO_3M", "FREQ_DESEM_MENSUAL", "RATIO_CUOTA_AVANCE",
             "RATIO_PENDIENTE_PLAZO", "INTER_AVANCE_SOW", "USO_TARJ_SOBRE_DEUDA", "CONSUMO_SOBRE_DEUDA",
             "CONVENIO_SOBRE_DEUDA", "RATIO_CONSUMO_CONVENIO", "SPREAD_TASA_ENT", "DIF_TASA_ACTUAL_MIN",
             "RATIO_TASA_ACTUAL_MAX"]
    return X[orden]


tr_p, te_p = features_propio(train), features_propio(test)
F_P = [c for c in tr_p.columns if c not in EXCL]
CAT_P = tr_p[F_P].select_dtypes(include="object").columns.tolist()
NUM_P = [c for c in F_P if c not in CAT_P]
LOG_P = [c for c in NUM_P if any(k in c for k in ["SALDO", "SALCAP", "MONTO", "MTOUSO", "INGRESO", "TICKET", "DEUDA"])
         and "RATIO" not in c and "PROP" not in c and "CONVENIO" not in c]
RESTO_P = [c for c in NUM_P if c not in LOG_P]


def modelo_propio(df_tr, df_te):
    sw = df_tr["FECHA"].map(PESOS_FECHA).fillna(1.0).values
    prep_hgb = ColumnTransformer([("num", "passthrough", NUM_P),
                                  ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_P)])
    m = Pipeline([("prep", prep_hgb), ("clf", HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200, max_leaf_nodes=31, min_samples_leaf=120, l2_regularization=10.0,
        categorical_features=list(range(len(NUM_P), len(F_P))), random_state=101))])
    m.fit(df_tr[F_P], df_tr["TARGET"], clf__sample_weight=sw)
    p_hgb = m.predict_proba(df_te[F_P])[:, 1]
    prep_lin = ColumnTransformer([
        ("log_num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("log", FunctionTransformer(log1p_clip, validate=False)),
                              ("rob", RobustScaler()), ("clip", FunctionTransformer(winsorize, validate=False)),
                              ("std", StandardScaler())]), LOG_P),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("rob", RobustScaler()),
                          ("clip", FunctionTransformer(winsorize, validate=False)),
                          ("std", StandardScaler())]), RESTO_P),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), CAT_P)])
    m = Pipeline([("prep", prep_lin), ("clf", LogisticRegression(C=0.3, solver="lbfgs", max_iter=500))])
    m.fit(df_tr[F_P], df_tr["TARGET"], clf__sample_weight=sw)
    p_lr = m.predict_proba(df_te[F_P])[:, 1]
    return 0.75 * p_hgb + 0.25 * p_lr


def curva_ganancia(y, p, pasos=100):
    orden = np.argsort(-p)
    y_ord = np.asarray(y)[orden]
    acum = np.cumsum(y_ord) / max(y_ord.sum(), 1)
    n = len(y_ord)
    filas = []
    for k in range(0, pasos + 1):
        i = int(round(k / pasos * n))
        filas.append({"PCT_CONTACTADOS": k / pasos, "PCT_CREDITOS_CAPTADOS": float(acum[i - 1]) if i > 0 else 0.0})
    return pd.DataFrame(filas)


# ============================================ 4. VALIDACIÓN OUT-OF-TIME (agosto)
log("Validación fuera de tiempo: entrena mayo-julio, predice agosto")
m_tr = train["FECHA"] < "2025-08-31"
m_va = train["FECHA"] == "2025-08-31"
va = train.loc[m_va, ["ID_REGISTRO", "ID_PERFIL", "TARGET"]].copy()
va["P_PROPIO"] = modelo_propio(tr_p[m_tr], tr_p[m_va])
log("  modelo propio listo")
if HACER_OOT_COMPLETO:
    va["P_V3"] = modelo_v3(tr_v3[m_tr], tr_v3[m_va])
    va["PROB"] = 0.5 * va["P_V3"] + 0.5 * va["P_PROPIO"]
    log("  ensamble v3 listo")
else:
    va["PROB"] = va["P_PROPIO"]

hist = train[m_tr]
val = va.groupby("ID_PERFIL").agg(TASA_REAL=("TARGET", "mean"), N=("TARGET", "size"),
                                  TASA_MODELO=("PROB", "mean"), TASA_PROPIO=("P_PROPIO", "mean")).reset_index()
val["BASE_PLANTILLA_05"] = 0.5
val["BASE_TASA_GLOBAL"] = hist["TARGET"].mean()
val = val.merge(hist.groupby("ID_PERFIL")["TARGET"].mean().rename("BASE_HIST_PERFIL").reset_index(), on="ID_PERFIL")
val = val.merge(hist[hist["FECHA"] < "2025-07-31"].groupby("ID_PERFIL")["TARGET"].mean()
                .rename("BASE_HIST_SIN_JULIO").reset_index(), on="ID_PERFIL")
val = val.merge(hist[hist["FECHA"] == "2025-07-31"].groupby("ID_PERFIL")["TARGET"].mean()
                .rename("BASE_ULTIMO_MES").reset_index(), on="ID_PERFIL")
val.to_csv(f"{OUT}/validacion_agosto.csv", index=False)

mae = {c: float(mean_absolute_error(val["TASA_REAL"], val[c])) for c in
       ["TASA_MODELO", "TASA_PROPIO", "BASE_PLANTILLA_05", "BASE_TASA_GLOBAL", "BASE_HIST_PERFIL",
        "BASE_HIST_SIN_JULIO", "BASE_ULTIMO_MES"]}
auc = float(roc_auc_score(va["TARGET"], va["PROB"]))
gan = curva_ganancia(va["TARGET"].values, va["PROB"].values)
gan.to_csv(f"{OUT}/curva_ganancia_agosto.csv", index=False)
print(json.dumps(mae, indent=1), "AUC:", round(auc, 5))

# ======================================== 5. MODELO FINAL (may-ago -> septiembre)
log("Entrenando modelo final con mayo-agosto")
p_v3 = modelo_v3(tr_v3, te_v3)
log("  v3 listo")
p_pr = modelo_propio(tr_p, te_p)
log("  propio listo")

cols_info = ["ID_REGISTRO", "ID_PERFIL", "AVANCE_CUO_TOT", "SOW_ENT", "EDAD", "GENERO", "INGRESO",
             "NROENT_TOT_RCC", "SALCAP_TOT_RCC", "SALDO_VIGENTE", "MESES_PENDIENTES_MAX",
             "PEOR_CALIFICACION_RCC_ULT12M", "NROENT_DIR_CONSUMO_RCC_3M", "MTOUSO_TARJETA_RCC"]
cli = test[cols_info].copy()
cli["P_V3"] = p_v3.round(6)
cli["P_PROPIO"] = p_pr.round(6)
cli["PROBABILIDAD"] = (0.5 * p_v3 + 0.5 * p_pr).round(6)
cli.to_csv(f"{OUT}/clientes_mvp.csv", index=False)

tasas = cli.groupby("ID_PERFIL", as_index=False)["PROBABILIDAD"].mean().rename(columns={"PROBABILIDAD": "TASA_RECALCULADA"})
oficial = None
for nombre in ("version_codigo_final.csv",):
    try:
        oficial = pd.read_csv(ruta(nombre))
    except FileNotFoundError:
        pass
if oficial is not None:
    chk = oficial.merge(tasas, on="ID_PERFIL")
    dif = (chk["TASA_ESTIMADA"] - chk["TASA_RECALCULADA"]).abs().max()
    print(f"Diferencia máxima vs version_codigo_final.csv: {dif:.6f}"
          + ("  (OK)" if dif < 0.002 else "  (revisar versiones de librerías)"))
    oficial.to_csv(f"{OUT}/tasas_finales.csv", index=False)
else:
    tasas.rename(columns={"TASA_RECALCULADA": "TASA_ESTIMADA"}).to_csv(f"{OUT}/tasas_finales.csv", index=False)

# historia mensual por perfil y deriva de datos
hist_m = train.groupby(["FECHA", "ID_PERFIL"])["TARGET"].mean().unstack(0)
hist_m.columns = [c[:7] for c in hist_m.columns]
hist_m.reset_index().to_csv(f"{OUT}/historico_perfiles.csv", index=False)
ago = train[train["FECHA"] == "2025-08-31"]
deriva = pd.DataFrame([{"VARIABLE": c, "AGOSTO": ago[c].mean(), "SEPTIEMBRE": test[c].mean()}
                       for c in ["AVANCE_CUO_TOT", "SOW_ENT", "SALCAP_TOT_RCC", "MTOUSO_TARJETA_RCC",
                                 "NROENT_DIR_CONSUMO_RCC_3M", "INGRESO", "EDAD"]])
deriva["CAMBIO_PCT"] = (deriva["SEPTIEMBRE"] / deriva["AGOSTO"] - 1) * 100
deriva.to_csv(f"{OUT}/deriva_ago_sep.csv", index=False)

resumen = {"mae_oot_agosto": mae, "auc_oot_agosto": auc, "mae_kaggle_privado": 0.004711,
           "tasa_global_mes": {k[:7]: float(v) for k, v in train.groupby("FECHA")["TARGET"].mean().items()},
           "lightgbm": HAS_LGBM, "xgboost": HAS_XGB, "segundos": round(time.time() - t0, 1)}
json.dump(resumen, open(f"{OUT}/resumen.json", "w"), indent=1)
log(f"Listo. Archivos en {OUT}/")
