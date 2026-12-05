# Radar de Demanda · Data League 2026 (Reto 2)

Modelo predictivo y herramienta de decisión comercial para estimar la proporción de desembolso de créditos de consumo en octubre de 2025 a través de 20 perfiles de clientes, optimizando la asignación de llamadas y campañas digitales.

* **Equipo:** 4 Sigmas (FIEECS – UNI / UNALM)
* **Métrica oficial declarada (Kaggle Private Leaderboard):** `MAE = 0.004711` (Top 10)
* **Métrica de validación local fuera de tiempo (Agosto 2025):** `MAE = 0.0164` (`AUC = 0.72`)
* **MVP en vivo (versión web / móvil):** [https://4-sigmas.studypamlove.workers.dev/](https://4-sigmas.studypamlove.workers.dev/)

---

## 1. Estructura del repositorio

El proyecto sigue la organización estándar requerida para auditoría y reproducción[cite: 2]:

```text
├── data/                  # Carpeta vacía (ignorada por Git). Colocar aquí entrenamiento.csv y prueba.csv
├── notebooks/             # Análisis exploratorio (EDA), pruebas de hipótesis y desarrollo experimental (codAlx7.ipynb)
├── src/                   # Scripts reproducibles de preparación, modelado, ensamble y generación de entrega
│   ├── codigo4.py         # Modelo v3 multi-algoritmo (Regresión Logística, RF, HGB, LightGBM, XGBoost)
│   └── generar_artefactos.py  # Pipeline end-to-end que reproduce exactamente la métrica de Kaggle
├── models/                # Artefactos y pesos guardados de los modelos entrenados (opcional)
├── mvp/                   # Aplicación interactiva (Mapa de demanda, Planificador, Simulador, Copiloto)
├── requirements.txt       # Dependencias y versiones exactas de librerías Python
└── README.md              # Documentación general, estructura e instrucciones de ejecución