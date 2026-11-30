import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

st.title('Predicción de la temperatura en ciudades de México')
st.image('mexico.jpg')
st.write('Esta aplicación predice la temperatura promedio de una ciudad de México según el mes y el año.')

st.header('Datos de entrada')

def user_input_features():
  # Entrada
  Ciudad = st.number_input('Ciudad (Acapulco = 1, Acuña = 2, Aguascalientes = 3):', min_value=1, max_value=3, value=1, step=1)
  Mes = st.number_input('Mes (1 a 12):', min_value=1, max_value=12, value=1, step=1)
  Anio = st.number_input('Año:', min_value=1800, max_value=2100, value=2025, step=1)

  Acuna = 0
  Aguascalientes = 0
  if Ciudad == 2:
    Acuna = 1
  if Ciudad == 3:
    Aguascalientes = 1

  user_input_data = {'Month': Mes,
                     'Year': Anio,
                     'Acuna': Acuna,
                     'Aguascalientes': Aguascalientes,
                     }

  features = pd.DataFrame(user_input_data, index=[0])

  return features

df = user_input_features()

# Cargar datos y preparar
datos = pd.read_csv('AmericaTemperaturesByCity.csv', encoding='latin-1')
mx = datos[datos['Country']=='Mexico']
mx = mx.dropna()
mx['Year'] = pd.to_datetime(mx['dt']).dt.year
mx['Month'] = pd.to_datetime(mx['dt']).dt.month
mx['Acuna'] = (mx['City']=='Acuña').astype(int)
mx['Aguascalientes'] = (mx['City']=='Aguascalientes').astype(int)

X = pd.DataFrame(mx, columns=['Month', 'Year', 'Acuna', 'Aguascalientes'])
y = mx['AverageTemperature']

LR = LinearRegression()
LR.fit(X, y)

b1 = LR.coef_
b0 = LR.intercept_
prediccion = b0 + b1[0]*df['Month'] + b1[1]*df['Year'] + b1[2]*df['Acuna'] + b1[3]*df['Aguascalientes']

st.subheader('Cálculo de la temperatura')
st.write('La temperatura esperada es de ', round(prediccion[0], 1), '°C')
