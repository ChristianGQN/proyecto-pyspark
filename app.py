import os
import streamlit as st
from funciones import descargar, calcular, palabras, recomendar

st.title('Proyecto PySpark - Gutenberg')

# Paso 1
st.header('1. Descargar libros')
n = st.number_input('Cuantos libros quieres?', 1, 100, 5)
if st.button('Descargar'):
    with st.spinner('Bajando...'):
        libros = descargar(n)
    st.success('Baje ' + str(len(libros)) + ' libros')

# Paso 2
st.header('2. Calcular similitudes')
if st.button('Calcular'):
    with st.spinner('Calculando con pyspark...'):
        calcular()
    st.success('Listo')

# cargar la lista de libros descargados (para los selectbox)
libros = [f.replace('.txt', '') for f in os.listdir('libros')] if os.path.isdir('libros') else []

# Paso 3
st.header('3. Palabras representativas')
if libros:
    sel = st.selectbox('Libro', libros)
    k = st.number_input('Cuantas palabras?', 1, 50, 10)
    if st.button('Ver palabras'):
        for p, w in palabras(sel, k):
            st.write('- ' + p + ' (' + str(round(w, 4)) + ')')
else:
    st.info('Primero descarga libros en el paso 1.')

# Paso 4
st.header('4. Recomendar libros')
if libros:
    sel2 = st.selectbox('Que libro te gusta?', libros)
    k2 = st.number_input('Cuantos recomendar?', 1, 20, 5)
    if st.button('Recomendar'):
        recs = recomendar(sel2, k2)
        for r, s in recs:
            st.write('- Libro ' + r + ' (similitud: ' + str(round(s, 4)) + ')')
else:
    st.info('Primero descarga libros en el paso 1.')
