import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from prophet import Prophet
from prophet.serialize import model_from_json, model_to_json
from core import ROOT, validar_serie, integrar, predecir, planificar, csv_bytes

st.set_page_config(page_title='Favorita Forecast',page_icon='📈',layout='wide')
AZUL='#245A87'; ROJO='#B22636'; GRIS='#94A3B8'

def fmt(x):
    return f'{x:,.2f}'.replace(',','_').replace('.',',').replace('_','.')
def millones(x): return fmt(x/1e6)+' M'
def fecha(x): return pd.Timestamp(x).strftime('%d/%m/%Y')
def grafico(fig):
    fig.update_layout(template='plotly_white',hovermode='x unified',margin=dict(l=10,r=10,t=40,b=10),legend=dict(orientation='h',y=1.1),yaxis_title='Volumen agregado de ventas',xaxis_title='Fecha')
    st.plotly_chart(fig,use_container_width=True)

@st.cache_data
def recursos():
    h=validar_serie(pd.read_csv(ROOT/'data/ventas_historicas.csv'))
    m=(ROOT/'models/modelo_prophet.json').read_text(encoding='utf-8')
    return h,m

@st.cache_data(max_entries=32)
def generar(serializado,dias):
    return predecir(model_from_json(serializado),dias)

if 'hist' not in st.session_state:
    st.session_state.hist,st.session_state.modelo=recursos()
    st.session_state.version='Original'
h=st.session_state.hist
corte=h.Fecha.max()
st.sidebar.title('Favorita Forecast')
st.sidebar.caption('Inteligencia de negocios · CRISP-DM')
pagina=st.sidebar.radio('Navegación',['Pronóstico de ventas','Planificación comercial','Evaluación del modelo','Actualización del modelo'])
st.sidebar.divider()
st.sidebar.write('**Modelo:** Prophet · '+st.session_state.version)
st.sidebar.write('**Último dato:** '+fecha(corte))
st.sidebar.caption('Proyecto académico no oficial. Ventas agregadas, no USD.')
st.title(pagina)
st.caption('CORPORACIÓN FAVORITA  /  ANALÍTICA PREDICTIVA')
if st.session_state.version=='Original':
    st.info('Caso histórico: datos hasta el 15/08/2017. Las proyecciones no corresponden a ventas actuales.')
else:
    st.warning('Modelo actualizado en esta sesión. Las métricas originales no validan esta nueva versión.')

if pagina=='Pronóstico de ventas':
    dias=st.selectbox('Horizonte de pronóstico (días)',[7,15,30,90,180,365],index=5)
    st.caption(f'Período solicitado: {fecha(corte+pd.Timedelta(days=1))} — {fecha(corte+pd.Timedelta(days=dias))}')
    if st.button('Generar pronóstico',type='primary'):
        with st.spinner('Ejecutando Prophet...'):
            st.session_state.forecast=generar(st.session_state.modelo,dias)
            st.session_state.forecast_key=(st.session_state.version,dias)
    if st.session_state.get('forecast_key')==(st.session_state.version,dias):
        f=st.session_state.forecast
        a,b,c=st.columns(3)
        a.metric('Volumen proyectado',millones(f.Pronostico.sum()))
        b.metric('Promedio diario',fmt(f.Pronostico.mean()))
        c.metric('Pico diario esperado',fmt(f.Pronostico.max()))
        fig=go.Figure()
        hh=h.tail(90)
        fig.add_scatter(x=hh.Fecha,y=hh.Ventas,name='Histórico preparado',line=dict(color=GRIS))
        fig.add_scatter(x=f.Fecha,y=f.Inferior,line=dict(width=0),showlegend=False,hoverinfo='skip')
        fig.add_scatter(x=f.Fecha,y=f.Superior,line=dict(width=0),fill='tonexty',fillcolor='rgba(36,90,135,.18)',name='Intervalo 80 %',hoverinfo='skip')
        fig.add_scatter(x=f.Fecha,y=f.Pronostico,name='Prophet',line=dict(color=AZUL))
        grafico(fig)
        st.caption('Intervalo diario de incertidumbre del 80 %, no garantía ni intervalo del total anual. El histórico preparado incluye imputaciones.')
        st.dataframe(f,use_container_width=True,hide_index=True)
        st.download_button('Descargar pronóstico CSV',csv_bytes(f),'pronostico.csv','text/csv')
        if (f.Pronostico<0).any(): st.warning('Hay predicciones negativas; revisar antes de utilizar. Se conservan las salidas originales del modelo.')
    else: st.write('Selecciona un horizonte y genera la proyección.')

elif pagina=='Planificación comercial':
    st.write('Compara los últimos 365 días históricos con los siguientes 365 días pronosticados.')
    meta=st.slider('Meta de crecimiento (%)',0,30,10)
    with st.spinner('Consultando el modelo Prophet...'):
        f=generar(st.session_state.modelo,365)
    p=planificar(h,f,meta)
    a,b,c=st.columns(3)
    a.metric('Volumen base',millones(p['base']))
    b.metric('Volumen proyectado',millones(p['pred']))
    c.metric('Meta comercial',millones(p['objetivo']))
    a,b,c=st.columns(3)
    a.metric('Crecimiento proyectado',fmt(p['crecimiento'])+' %',delta=fmt(p['crecimiento']-meta)+' pp frente a meta')
    b.metric('Cumplimiento proyectado',fmt(p['cumplimiento'])+' %')
    c.metric('Brecha pendiente',millones(p['brecha']))
    if p['brecha']>0: st.warning('El pronóstico no alcanza la meta: se requieren acciones comerciales adicionales.')
    else: st.success('El pronóstico alcanza o supera la meta. No implica que las ventas futuras estén garantizadas.')
    fig=go.Figure(go.Bar(x=['Histórico','Pronóstico','Meta'],y=[p['base'],p['pred'],p['objetivo']],marker_color=[GRIS,AZUL,ROJO]))
    fig.update_layout(yaxis_title='Volumen agregado',template='plotly_white')
    st.plotly_chart(fig,use_container_width=True)
    # Bloques consecutivos de hasta 30 días; igual número de días en ambos períodos.
    base=h.tail(365).reset_index(drop=True); ff=f.reset_index(drop=True)
    tabla=pd.DataFrame({'Periodo':ff.Fecha.dt.strftime('%Y-%m-%d'),'Historico':base.Ventas,'Pronostico':ff.Pronostico})
    tabla['Meta']=tabla.Historico*(1+meta/100)
    tabla['Fecha']=ff.Fecha
    tabla['Bloque']=tabla.index//30+1
    mensual=tabla.groupby('Bloque',as_index=False).agg(Inicio=('Fecha','min'),Fin=('Fecha','max'),Historico=('Historico','sum'),Pronostico=('Pronostico','sum'),Meta=('Meta','sum'))
    mensual['Brecha']=mensual.Meta-mensual.Pronostico
    st.subheader('Planificación por bloques de 30 días')
    st.caption('Se compara por posición dentro de cada año de 365 días; el último bloque tiene cinco días. La meta se distribuye según el volumen histórico de cada bloque.')
    st.plotly_chart(px.bar(mensual,x='Bloque',y=['Pronostico','Meta'],barmode='group',color_discrete_sequence=[AZUL,ROJO]),use_container_width=True)
    st.dataframe(mensual,use_container_width=True,hide_index=True)
    st.download_button('Descargar planificación CSV',csv_bytes(mensual),'planificacion.csv','text/csv')
    st.caption('Cambiar la meta no modifica el pronóstico. El histórico incluye imputaciones.')

elif pagina=='Evaluación del modelo':
    m=pd.read_csv(ROOT/'data/metricas_modelos.csv')
    e=pd.read_csv(ROOT/'data/evaluacion_pronosticos.csv',parse_dates=['Fecha'])
    st.write('Evaluación original: '+fecha(e.Fecha.min())+' — '+fecha(e.Fecha.max()))
    r=m[m.Modelo=='Prophet'].iloc[0]
    a,b,c=st.columns(3); a.metric('MAE',fmt(r.MAE)); b.metric('RMSE',fmt(r.RMSE)); c.metric('MAPE',fmt(r['MAPE (%)'])+' %')
    st.dataframe(m,use_container_width=True,hide_index=True)
    met=st.selectbox('Comparar por métrica',['MAE','RMSE','MAPE (%)'])
    st.plotly_chart(px.bar(m,x='Modelo',y=met,color='Modelo'),use_container_width=True)
    modelos=st.multiselect('Modelos a visualizar',['Holt_Winters','SARIMA','Prophet'],default=['Prophet'])
    fig=go.Figure(); fig.add_scatter(x=e.Fecha,y=e.Ventas_Reales,name='Serie preparada',line=dict(color=GRIS))
    for nombre in modelos: fig.add_scatter(x=e.Fecha,y=e[nombre],name=nombre)
    grafico(fig)
    st.write('Prophet obtuvo menor MAE y RMSE; Holt-Winters obtuvo menor MAPE. Una sola partición no demuestra estabilidad en múltiples ventanas.')
    st.caption('MAE y RMSE se expresan en volumen agregado diario; MAPE en %. El período de prueba incluye datos imputados.')
    st.download_button('Descargar evaluación CSV',csv_bytes(e),'evaluacion.csv','text/csv')

else:
    st.write('Actualización experimental con ventas diarias observadas. No cargar predicciones como datos reales.')
    st.warning('Los cambios solo permanecen en la sesión. Descarga los recursos actualizados para conservarlos. El modelo original no se sobrescribe.')
    st.caption('CSV separado por comas, decimales con punto, fecha AAAA-MM-DD. Sin días faltantes, duplicados ni solapamientos.')
    ejemplo=pd.DataFrame({'Fecha':[corte+pd.Timedelta(days=1)],'Ventas':[0]})
    st.download_button('Descargar plantilla (reemplazar el cero por el dato observado)',csv_bytes(ejemplo),'plantilla.csv','text/csv')
    archivo=st.file_uploader('Nuevos registros',type=['csv'])
    if archivo is not None:
        try:
            nuevo=integrar(h,pd.read_csv(archivo))
            st.success(f'Validación correcta: {len(nuevo)-len(h)} nuevos días.')
            st.dataframe(nuevo.tail(10),hide_index=True)
            if st.button('Reentrenar Prophet',type='primary'):
                with st.spinner('Entrenando con todo el histórico actualizado...'):
                    candidato=Prophet(yearly_seasonality=True,weekly_seasonality=True,daily_seasonality=False,seasonality_mode='additive',interval_width=.8)
                    candidato.fit(nuevo.rename(columns={'Fecha':'ds','Ventas':'y'}))
                    predecir(candidato,7) # prueba de ejecución antes de activar
                    st.session_state.modelo=model_to_json(candidato)
                    st.session_state.hist=nuevo
                    st.session_state.version='Actualizado '+fecha(nuevo.Fecha.max())
                    st.session_state.pop('forecast_key',None)
                st.rerun()
        except Exception as exc: st.error(f'No se pudo actualizar: {exc}')
    if st.session_state.version!='Original':
        st.download_button('Descargar modelo actualizado JSON',st.session_state.modelo,'modelo_prophet.json','application/json')
        st.download_button('Descargar histórico actualizado CSV',csv_bytes(h),'ventas_historicas.csv','text/csv')
        if st.button('Restaurar modelo original'):
            st.session_state.hist,st.session_state.modelo=recursos();st.session_state.version='Original';st.session_state.pop('forecast_key',None);st.rerun()
