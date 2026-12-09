# ==========================================
# WATCHWISE - PROTOTIPO SPRINT 5 (Render)
# Grupo Neister: Ana Carolina Meister · Paula Neira González
# ==========================================
import os
import html
import pandas as pd
import numpy as np
import nltk
import gradio as gr
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import movie_reviews
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import train_test_split
from sklearn import svm
from deep_translator import GoogleTranslator

nltk.download("vader_lexicon", quiet=True)
nltk.download("movie_reviews", quiet=True)

# ------------------------------------------
# 1. CARGA Y LIMPIEZA DEL DATASET
# ------------------------------------------
RUTA_DATASET = "series_data_clean.csv"   # el CSV tiene que estar en el repositorio, junto a app.py

datos = pd.read_csv(RUTA_DATASET)
datos = datos.drop_duplicates()
datos["Overview"] = datos["Overview"].fillna("Sin descripción disponible")
datos["IMDB_Rating"] = datos["IMDB_Rating"].astype(float)

if "id_serie" not in datos.columns:
    datos["id_serie"] = datos.index + 1

columnas_a_renombrar = {
    "Series_Title": "titulo",
    "Genre": "genero",
    "Overview": "descripcion",
    "IMDB_Rating": "valoracion",
}
datos = datos.rename(columns={k: v for k, v in columnas_a_renombrar.items() if k in datos.columns})
datos = datos.reset_index(drop=True)
datos["descripcion"] = datos["descripcion"].fillna("")

# ------------------------------------------
# 2. CRUD DE SERIES
# ------------------------------------------
def añadir_serie(df, titulo, genero, descripcion, valoracion):
    if not titulo or not genero:
        return df, "Error: El título y el género son obligatorios."
    nuevo_id = int(df["id_serie"].max() + 1) if not df.empty else 1
    nueva_fila = pd.DataFrame({
        "id_serie": [nuevo_id],
        "titulo": [titulo],
        "genero": [genero],
        "descripcion": [descripcion],
        "valoracion": [valoracion],
    })
    return pd.concat([df, nueva_fila], ignore_index=True), f"Éxito: '{titulo}' añadida con ID {nuevo_id}."

def consultar_serie(df, id_serie=None, genero=None, titulo=None):
    if id_serie is not None:
        resultado = df[df["id_serie"] == id_serie]
        if resultado.empty:
            return f"Error: No existe la serie con ID {id_serie}."
        return resultado
    elif titulo is not None and titulo.strip() != "":
        resultado = df[df["titulo"].str.contains(titulo, case=False, na=False)]
        if resultado.empty:
            return f"Error: No existe ninguna serie que contenga '{titulo}'."
        return resultado
    elif genero is not None and genero.strip() != "":
        return df[df["genero"].str.contains(genero, case=False, na=False)]
    return "Error: Indica un ID, un título o un género."

def modificar_serie(df, id_serie, columna, nuevo_valor):
    if id_serie not in df["id_serie"].values:
        return df, f"Error: No se puede modificar. El ID {id_serie} no existe."
    if columna not in df.columns:
        return df, f"Error: La columna '{columna}' no existe."
    df.loc[df["id_serie"] == id_serie, columna] = nuevo_valor
    return df, f"Éxito: Serie {id_serie} actualizada ({columna} -> {nuevo_valor})."

def eliminar_serie(df, id_serie):
    if id_serie not in df["id_serie"].values:
        return df,
