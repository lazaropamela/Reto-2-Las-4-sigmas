# Radar de Demanda · Data League 2026 · Reto 2

## Plan A: app en Streamlit
1. Pon en esta carpeta: entrenamiento.csv, prueba.csv, mapa_perfiles_reto2.csv,
   plantilla_envio_reto2.csv y version_codigo_final.csv.
   (La carpeta artefactos/ ya viene generada: si no cambian nada, sáltense el paso 3.)
2. pip install -r requirements.txt
3. python generar_artefactos.py     (unos 3-6 min; reproduce v3 + modelo propio)
4. streamlit run app.py              (se abre en http://localhost:8501)

## Plan B: HTML (sin internet, sin instalar nada)
Doble clic en radar_de_demanda.html. Funciona solo con los datos agregados.
Para el ranking cliente por cliente y la ficha del copiloto: en la pestaña
Planificador, arrastren artefactos/clientes_mvp.csv.

Atajos del HTML: teclas 1 a 7 cambian de pestaña.

## Orden de reproducción del resultado de Kaggle
codigo4.py -> envio_v3.csv ; codAlx7.ipynb -> version_codigo_final.csv (MAE privado 0.004711).
generar_artefactos.py reproduce ambos en un solo script y guarda la probabilidad de cada cliente;
su promedio por perfil coincide con version_codigo_final.csv (diferencia máx. ~0.001 por versiones de librerías).
