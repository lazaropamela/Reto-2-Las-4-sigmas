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


