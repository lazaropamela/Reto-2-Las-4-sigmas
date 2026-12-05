## Estructura del Repositorio
* `data/`: Carpeta vacía destinada a los archivos oficiales de entrada (`entrenamiento.csv`, `prueba.csv`, `mapa_perfiles_reto2.csv`, `plantilla_envio_reto2.csv`).
* `notebooks/`: Notebook principal (`codAlx7.ipynb`) con el análisis, ingeniería de variables, validación Out-of-Time y ensamble final.
* `src/`: Archivo base del primer ensamble (`envio_v3.csv`) utilizado en el promedio 50/50.
* `mvp/`: Aplicación web interactiva autocontenida (`radar_de_demanda.html`).

## Cómo ejecutar paso a paso
1. Colocar los 4 archivos oficiales del reto (`entrenamiento.csv`, `prueba.csv`, `mapa_perfiles_reto2.csv`, `plantilla_envio_reto2.csv`) y `envio_v3.csv` en la ruta configurada en el notebook.
2. Instalar las dependencias:
   ```bash
   pip install -r requirements.txt

Reto-2-Las-4-sigmas/
├── Data/                                   # Carpeta vacía destinada a los 4 archivos oficiales de entrada
├── Notebooks/                              # Análisis exploratorio, ingeniería de variables y modelado
│   └── codAlx7.ipynb                       # Notebook principal de modelado y ensamble
├── scr/                                    # Artefactos base para reproducción del ensamble
│   └── envio_v3.csv                        # Predicciones base del primer modelo (v3)
├── mvp/                                    # Aplicación web interactiva y solución Streamlit
│   ├── Radar_de_Demandaa.html              # Versión HTML autocontenida del MVP (sin conexión)
│   └── radar_de_demanda/                   # Aplicación completa en Streamlit + generador de artefactos
│       ├── .streamlit/config.toml          # Configuración visual de Streamlit
│       ├── artefactos/                     # Tablas precalculadas para el tablero
│       │   ├── clientes_mvp.csv            # Base puntuada de clientes para priorización
│       │   ├── curva_ganancia_agosto.csv   # Curva de ganancia acumulada en validación
│       │   ├── deriva_ago_sep.csv          # Monitoreo de deriva entre agosto y septiembre
│       │   ├── historico_perfiles.csv      # Evolución histórica por perfil
│       │   ├── resumen.json                # Métricas y KPIs globales del modelo
│       │   ├── tasas_finales.csv           # Tasas proyectadas de desembolso para octubre
│       │   └── validacion_agosto.csv       # Resultados comparativos vs. líneas base
│       ├── app.py                          # Aplicación principal en Streamlit
│       ├── generar_artefactos.py           # Script que regenera todos los CSV/JSON en artefactos/
│       ├── radar_de_demanda.html           # Copia autocontenida del MVP web
│       ├── presentacion.pptx               # Presentación oficial del equipo (pitch 6 min)
│       ├── requirements.txt                # Dependencias específicas de la app Streamlit
│       └── LEEME.md                        # Guía rápida del módulo MVP
├── requeriments.txt                        # Dependencias principales del entorno de modelado
└── README.md                               # Documentación general, estructura e instrucciones de ejecución
