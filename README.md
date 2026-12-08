# Favorita Forecast
Proyecto académico de Business Intelligence / CRISP-DM. Prophet 1.5.0 entrenado con ventas diarias agregadas (2013–2017). No son ingresos monetarios ni previsiones actuales.

## Ejecutar localmente
Con Python 3.13 y desde la carpeta del proyecto:
```
python -m venv .venv
```
Windows PowerShell: `.\.venv\Scripts\Activate.ps1` (o ejecutar directamente `.venv\Scripts\python.exe`). macOS/Linux: `source .venv/bin/activate`.
```
python -m pip install -r requirements.txt
python validar.py
python -m streamlit run app.py
```
La validación compara pronósticos puntuales con el CSV original. Los intervalos pueden variar por simulación aleatoria.

## Publicar
Crear repositorio GitHub vacío, subir el contenido de esta carpeta (no el ZIP), incluyendo `.streamlit`. En share.streamlit.io conectar GitHub, crear app desde repositorio existente, elegir rama main, archivo app.py y Python 3.13 en Advanced settings. Deploy. No se necesitan secretos. Revisar permisos de publicación de datos Kaggle; preferir repositorio privado si corresponde.

## Módulos
- Pronóstico: ejecuta model_from_json y predict para 7–365 días. No lee el CSV de referencia para generar predicciones.
- Planificación: compara 365 días preparados con 365 proyectados y meta configurable (10 % por defecto). Bloques equivalentes de 30 días, último de 5 días.
- Evaluación: métricas originales y predicciones de prueba. No acredita estabilidad en múltiples cortes.
- Actualización: acepta CSV Fecha,Ventas, con fechas nuevas consecutivas y valores numéricos no negativos; entrena una nueva instancia de Prophet con la misma configuración principal. Solo sesión, sin almacenamiento persistente ni autenticación. Descargar JSON y CSV para conservar; para promoverlos a producción validar antes de reemplazar los archivos del repositorio. Las métricas de evaluación y el CSV de referencia deben actualizarse si se cambia el modelo base.

El histórico contiene imputaciones de Navidad; no se distingue una bandera de imputación en el CSV suministrado. Las predicciones son agregadas, sin filtros por sucursal o familia. No se suman los límites diarios como intervalo anual.

## Dependencias
Versiones del usuario: Python 3.13.18, Prophet 1.5.0, pandas 2.2.3, NumPy 2.4.6. Streamlit y Plotly se declaran con rangos compatibles previstos, no verificados en ejecución en el entorno de generación. Si la nube no ofrece 3.13.18 exacto, seleccionar 3.13 y ejecutar las pruebas.
