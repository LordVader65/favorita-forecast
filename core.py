from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

def validar_serie(df):
    if not {'Fecha','Ventas'}.issubset(df.columns):
        raise ValueError('Se requieren las columnas Fecha y Ventas.')
    x = df[['Fecha','Ventas']].copy()
    x['Fecha'] = pd.to_datetime(x.Fecha, format='%Y-%m-%d', errors='raise')
    x['Ventas'] = pd.to_numeric(x.Ventas, errors='raise')
    if x.empty or x.isna().any().any() or not np.isfinite(x.Ventas).all():
        raise ValueError('Archivo vacío, nulos o valores no finitos.')
    if (x.Ventas < 0).any() or x.Fecha.duplicated().any():
        raise ValueError('Existen ventas negativas o fechas duplicadas.')
    x = x.sort_values('Fecha').reset_index(drop=True)
    if not x.Fecha.equals(pd.Series(pd.date_range(x.Fecha.min(), x.Fecha.max(), freq='D'))):
        raise ValueError('La serie debe contener exactamente un registro por día, sin fechas faltantes.')
    return x

def integrar(hist, nuevos):
    nuevos = validar_serie(nuevos)
    if nuevos.Fecha.min() != hist.Fecha.max() + pd.Timedelta(days=1):
        raise ValueError('Los nuevos datos deben comenzar al día siguiente del último registro histórico, sin solapamientos ni saltos.')
    return validar_serie(pd.concat([hist,nuevos],ignore_index=True))

def predecir(modelo, dias):
    if not 1 <= dias <= 365:
        raise ValueError('Horizonte permitido: 1 a 365 días.')
    f = modelo.predict(modelo.make_future_dataframe(periods=dias,freq='D',include_history=False))
    return f.rename(columns={'ds':'Fecha','yhat':'Pronostico','yhat_lower':'Inferior','yhat_upper':'Superior'})[['Fecha','Pronostico','Inferior','Superior']]

def planificar(hist, futuro, meta):
    if len(futuro)!=365 or len(hist)<365:
        raise ValueError('Se requieren 365 días históricos y 365 proyectados.')
    base = hist.tail(365).Ventas.sum()
    if base <= 0: raise ValueError('La base histórica debe ser positiva.')
    pred = futuro.Pronostico.sum()
    objetivo = base*(1+meta/100)
    return dict(base=base,pred=pred,objetivo=objetivo,crecimiento=100*(pred/base-1),cumplimiento=100*pred/objetivo,brecha=max(0,objetivo-pred))

def csv_bytes(df):
    return df.to_csv(index=False,date_format='%Y-%m-%d').encode('utf-8-sig')
