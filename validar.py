from core import ROOT, validar_serie, predecir, planificar
import pandas as pd
import numpy as np
from prophet.serialize import model_from_json
h=validar_serie(pd.read_csv(ROOT/'data/ventas_historicas.csv'))
m=model_from_json((ROOT/'models/modelo_prophet.json').read_text())
assert len(h)==1688
assert np.allclose(m.history.y,h.Ventas)
f=predecir(m,365)
r=pd.read_csv(ROOT/'data/pronostico_ventas_365_dias_favorita.csv',parse_dates=['Fecha'])
assert f.Fecha.equals(r.Fecha)
assert np.allclose(f.Pronostico,r.Venta_Pronosticada,rtol=1e-6,atol=.1)
assert (f.Inferior<=f.Superior).all()
print('Validación del modelo y pronóstico puntual: OK')
print(planificar(h,f,10))
