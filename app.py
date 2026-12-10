# ==========================================
# WATCHWISE - PROTOTIPO SPRINT 5 (Render)
# Grupo Neister: Ana Carolina Meister · Paula Neira González
# ==========================================
import os
import html
import base64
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
from deep_translator import GoogleTranslator, MyMemoryTranslator

nltk.download("vader_lexicon", quiet=True)
nltk.download("movie_reviews", quiet=True)

# ------------------------------------------
# 1. CARGA Y LIMPIEZA DEL DATASET
# ------------------------------------------
RUTA_DATASET = "series_data_clean.csv"   # el CSV tiene que estar en el repositorio, junto a app.py

def leer_csv(ruta):
    """Lee el CSV aunque se haya guardado desde Excel (separador ; en vez de , y codificación de Windows)."""
    for codificacion in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(ruta, encoding=codificacion)
            if df.shape[1] == 1:                       # todo en una columna: el separador era ;
                df = pd.read_csv(ruta, sep=";", encoding=codificacion)
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"No se pudo leer {ruta}")

print("Cargando dataset...", flush=True)
datos = leer_csv(RUTA_DATASET)
print(f"Dataset cargado: {len(datos)} series y columnas {list(datos.columns)}", flush=True)
datos = datos.drop_duplicates()
datos["Overview"] = datos["Overview"].fillna("Sin descripción disponible")
# Excel en español guarda los decimales con coma (8,9): se convierten a punto antes de pasar a número
datos["IMDB_Rating"] = pd.to_numeric(datos["IMDB_Rating"].astype(str).str.replace(",", ".", regex=False), errors="coerce")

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
        return df, f"Error: No se puede eliminar. El ID {id_serie} no existe."
    df = df[df["id_serie"] != id_serie]
    df = df.reset_index(drop=True)
    return df, f"Éxito: Serie con ID {id_serie} eliminada."

# ------------------------------------------
# 3. SISTEMA DE RECOMENDACIÓN (contenido 90 % + sentimiento 10 %)
# ------------------------------------------
print("Calculando el sistema de recomendación...", flush=True)
tfidf = TfidfVectorizer(stop_words="english")
matriz_tfidf = tfidf.fit_transform(datos["descripcion"])
distancia_texto = pairwise_distances(matriz_tfidf, metric="cosine")

sia = SentimentIntensityAnalyzer()
datos["sentimiento"] = datos["descripcion"].apply(lambda t: sia.polarity_scores(str(t))["compound"])
distancia_sentimiento = pairwise_distances(datos[["sentimiento"]].values, metric="euclidean")
if distancia_sentimiento.max() > 0:
    distancia_sentimiento /= distancia_sentimiento.max()

alpha_elegido = 0.9
distancia_combinada = alpha_elegido * distancia_texto + (1.0 - alpha_elegido) * distancia_sentimiento

def recomendar_por_matriz(titulo_buscado, matriz_dist, n=5):
    if titulo_buscado not in datos["titulo"].values:
        return pd.DataFrame({"Mensaje": [f"No se encontró '{titulo_buscado}' en el catálogo."]})
    idx = datos[datos["titulo"] == titulo_buscado].index[0]
    orden = matriz_dist[idx].argsort()
    indices_rec = [i for i in orden if i != idx][:int(n)]
    return datos.iloc[indices_rec][["Poster_Link", "titulo", "genero", "sentimiento", "valoracion", "descripcion"]]

# ------------------------------------------
# 4. SISTEMA DE VALORACIÓN (SVM lineal entrenado con movie_reviews)
# ------------------------------------------
print("Entrenando el clasificador de valoración...", flush=True)
datos_reviews = [
    (" ".join(movie_reviews.words(fileid)), categoria)
    for categoria in movie_reviews.categories()
    for fileid in movie_reviews.fileids(categoria)
]
df_reviews = pd.DataFrame(datos_reviews, columns=["texto", "categoria"])
df_reviews["valoracion"] = (df_reviews["categoria"] == "pos").astype(int)

# Misma partición 60 / 20 / 20 que en el notebook
X_train, X_resto, y_train, y_resto = train_test_split(
    df_reviews["texto"], df_reviews["valoracion"], test_size=0.4,
    stratify=df_reviews["valoracion"], random_state=42
)

vectorizador_val = TfidfVectorizer(stop_words="english", max_features=10000)
vectorizador_val.fit(X_train)
modelo_ganador = svm.SVC(kernel="linear").fit(vectorizador_val.transform(X_train), y_train)

ETIQUETA = {1: "Like (1)", 0: "No Like (0)"}
df_valoraciones = pd.DataFrame(columns=["id_val", "usuario", "serie", "valoracion", "origen", "comentario"])

def guardar_valoracion(usuario, item, prediccion_num, origen="manual", texto=""):
    global df_valoraciones
    if not usuario or not str(usuario).strip() or not item:
        return df_valoraciones, "Error: El nombre de usuario y la serie son obligatorios."
    usuario = str(usuario).strip()
    etiqueta_str = ETIQUETA[int(prediccion_num)]

    filtro = (df_valoraciones["usuario"].str.lower() == usuario.lower()) & (df_valoraciones["serie"] == item)
    if filtro.any():
        df_valoraciones.loc[filtro, ["valoracion", "origen", "comentario"]] = [etiqueta_str, origen, texto]
        return df_valoraciones, f"Éxito: Valoración ({origen}) actualizada para '{item}' -> {etiqueta_str}."

    nuevo_id = int(df_valoraciones["id_val"].max() + 1) if not df_valoraciones.empty else 1
    nueva = pd.DataFrame([{
        "id_val": nuevo_id, "usuario": usuario, "serie": item,
        "valoracion": etiqueta_str, "origen": origen, "comentario": texto,
    }])
    df_valoraciones = pd.concat([df_valoraciones, nueva], ignore_index=True)
    return df_valoraciones, f"Éxito: Valoración ({origen}) guardada con ID {nuevo_id} -> {etiqueta_str}."

def consultar_valoraciones(usuario_filtro=""):
    if not usuario_filtro or not str(usuario_filtro).strip():
        return df_valoraciones
    return df_valoraciones[df_valoraciones["usuario"].str.contains(str(usuario_filtro).strip(), case=False, na=False)]

def eliminar_valoracion(id_val):
    global df_valoraciones
    if id_val not in df_valoraciones["id_val"].values:
        return df_valoraciones, f"Error: No existe la valoración con ID {id_val}."
    df_valoraciones = df_valoraciones[df_valoraciones["id_val"] != id_val].reset_index(drop=True)
    return df_valoraciones, f"Éxito: Valoración con ID {id_val} eliminada."

def traducir_al_ingles(texto):
    """Prueba Google; si falla (por ejemplo, por límite de peticiones), MyMemory; si también falla, devuelve el texto original."""
    try:
        return GoogleTranslator(source="auto", target="en").translate(texto), "Google"
    except Exception:
        pass
    try:
        return MyMemoryTranslator(source="spanish", target="english").translate(texto), "MyMemory"
    except Exception:
        return texto, "sin traducción"

def valoracion_automatica_traducida(comentario):
    texto = str(comentario).strip()
    texto_en, _ = traducir_al_ingles(texto)
    vector = vectorizador_val.transform([texto_en.lower().strip()])
    return int(modelo_ganador.predict(vector)[0])

# ------------------------------------------
# 5. FUNCIONES DE LA INTERFAZ (wrappers)
# ------------------------------------------
titulos_series = sorted(datos["titulo"].dropna().unique().tolist())

def obtener_id(entrada):
    if not entrada or str(entrada).strip() == "":
        return None
    if str(entrada).strip().isdigit():
        return int(entrada)
    coincidencias = datos[datos["titulo"].str.contains(str(entrada), case=False, na=False)]
    if not coincidencias.empty:
        return int(coincidencias.iloc[0]["id_serie"])
    return None

def wrapper_añadir(titulo, genero, descripcion, valoracion):
    global datos
    datos, msj = añadir_serie(datos, titulo, genero, descripcion, valoracion)
    return datos.tail(), msj

def wrapper_consultar(entrada_busqueda, genero):
    es_numero = str(entrada_busqueda).strip().isdigit()
    id_val = int(entrada_busqueda) if es_numero else None
    titulo_val = None if es_numero else entrada_busqueda
    genero_val = genero if str(genero).strip() != "" else None
    resultado = consultar_serie(datos, id_serie=id_val, titulo=titulo_val, genero=genero_val)
    if isinstance(resultado, str):
        return pd.DataFrame(), resultado
    return resultado, "Consulta realizada con éxito."

def wrapper_modificar(entrada_busqueda, columna, nuevo_valor):
    global datos
    id_serie = obtener_id(entrada_busqueda)
    if id_serie is None:
        return pd.DataFrame(), f"Error: No se encontró la serie '{entrada_busqueda}'."
    if columna == "valoracion":
        try:
            nuevo_valor = float(nuevo_valor)
        except ValueError:
            pass
    datos, msj = modificar_serie(datos, id_serie, columna, nuevo_valor)
    return datos[datos["id_serie"] == id_serie], msj

def wrapper_eliminar(entrada_busqueda):
    global datos
    id_serie = obtener_id(entrada_busqueda)
    if id_serie is None:
        return pd.DataFrame(), f"Error: No se encontró la serie '{entrada_busqueda}'."
    datos, msj = eliminar_serie(datos, id_serie)
    return datos.tail(), msj

def recomendar_ui(titulo_seleccionado, alpha, n):
    matriz = float(alpha) * distancia_texto + (1.0 - float(alpha)) * distancia_sentimiento
    return recomendar_por_matriz(titulo_seleccionado, matriz, int(n))

def valorar_manual_ui(usuario, item, decision_str, comentario):
    pred_num = 1 if decision_str == "Like" else 0
    tabla, msj = guardar_valoracion(usuario, item, pred_num, origen="manual", texto=comentario)
    return msj, tabla

def valorar_automatica_ui(usuario, item, comentario):
    if not comentario or not str(comentario).strip():
        return "Error: Escribe una reseña o comentario para que el modelo SVM prediga la valoración.", consultar_valoraciones()
    prediccion = valoracion_automatica_traducida(comentario)
    tabla, msj = guardar_valoracion(usuario, item, prediccion, origen="automática", texto=comentario)
    return f"Predicción automática SVM: {ETIQUETA[prediccion]} | {msj}", tabla

def filtrar_val_ui(usuario_filtro):
    return consultar_valoraciones(usuario_filtro)

def eliminar_val_ui(id_val):
    tabla, msj = eliminar_valoracion(int(id_val))
    return msj, tabla

def wrapper_wishlist_simulada(titulo):
    return f"(simulado) '{titulo}' se ha añadido a tu Wishlist correctamente."

def wrapper_compatibilidad_simulada():
    return "(simulado) Calculando afinidad con tus seguidores... ¡Tenéis un 85% de compatibilidad!"

# ------------------------------------------
# 6. ESTILO VISUAL (colores de WatchWise: azul marino y dorado)
#    Los estilos van escritos dentro de cada etiqueta (style="...") y se usan <div> en vez de <h1>/<p>,
#    para que los estilos propios de Gradio no cambien los colores.
# ------------------------------------------
AZUL = "#1f2d4f"
DORADO = "#e3c873"

# Logo: si existe logo.png en el repositorio se muestra la imagen; si no, el emoji del búho
def logo_base64(ruta="logo.png"):
    try:
        with open(ruta, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except Exception:
        return None

LOGO = logo_base64()


# La cabecera se dibuja como una imagen SVG dentro de una etiqueta <img>.
# Así los estilos de Gradio no pueden cambiar sus colores (antes el texto salía oscuro).
if LOGO:
    LOGO_SVG = f'<image href="data:image/png;base64,{LOGO}" x="24" y="20" width="80" height="80" preserveAspectRatio="xMidYMid meet"/>'
else:
    LOGO_SVG = '<text x="64" y="78" font-size="56" text-anchor="middle">🦉</text>'

SVG_CABECERA = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 120" width="760" height="120">
  <rect x="0" y="0" width="760" height="120" rx="16" ry="16" fill="{AZUL}"/>
  {LOGO_SVG}
  <text x="124" y="62" fill="{DORADO}" font-family="Segoe UI, Helvetica, Arial, sans-serif"
        font-size="40" font-weight="800">WatchWise</text>
  <text x="126" y="92" fill="#f5f0e1" font-family="Segoe UI, Helvetica, Arial, sans-serif"
        font-size="18">Descubre qué ver. Disfruta cada serie. · Prototipo Sprint 5</text>
</svg>"""

CABECERA_HTML = (
    '<img alt="WatchWise - Prototipo Sprint 5" style="width:100%; max-width:760px; height:auto; display:block; margin:0 auto 6px auto;" '
    'src="data:image/svg+xml;base64,' + base64.b64encode(SVG_CABECERA.encode("utf-8")).decode() + '">'
)

ESTILO_REJILLA = "display:grid; grid-template-columns:repeat(auto-fill, minmax(160px, 1fr)); gap:16px; margin-top:8px;"
ESTILO_TARJETA = ("background:#ffffff !important; border-radius:12px; padding:10px; text-align:center; "
                  "box-shadow:0 2px 10px rgba(0,0,0,.12);")
ESTILO_POSTER = (f"height:210px; border-radius:8px; margin-bottom:8px; background-color:{AZUL}; "
                 "background-size:cover; background-position:center; background-repeat:no-repeat;")

def tarjetas_html(df):
    """Dibuja una tarjeta (póster, título, género y nota) por cada serie de la tabla."""
    tarjetas = ""
    for _, fila in df.iterrows():
        poster = str(fila.get("Poster_Link", ""))
        imagen = f"background-image:url('{poster}');" if poster.startswith("http") else ""
        tarjetas += f"""
        <div style="{ESTILO_TARJETA}">
            <div style="{ESTILO_POSTER} {imagen}"></div>
            <div style="color:{AZUL} !important; font-weight:700; font-size:.95rem;">{html.escape(str(fila.get('titulo', '')))}</div>
            <div style="color:#666666 !important; font-size:.8rem; margin-top:2px;">{html.escape(str(fila.get('genero', '')))}</div>
            <div style="color:#b8860b !important; font-weight:700; margin-top:4px;">⭐ {fila.get('valoracion', '')}</div>
        </div>"""
    return f'<div style="{ESTILO_REJILLA}">{tarjetas}</div>'

def recomendar_tarjetas(titulo, alpha, n):
    rec = recomendar_ui(titulo, alpha, n)
    if "Mensaje" in rec.columns:
        return f"<div>{html.escape(rec['Mensaje'].iloc[0])}</div>", rec
    tabla = rec[["titulo", "genero", "valoracion", "descripcion"]]
    return tarjetas_html(rec), tabla

MAX_TARJETAS_CATALOGO = 60   # para que la página no vaya lenta con 2.000 series

def consultar_con_tarjetas(entrada_busqueda, genero):
    """Buscar en el catálogo. Si no se escribe nada, muestra el catálogo completo (las primeras series en tarjetas)."""
    if not str(entrada_busqueda).strip() and not str(genero).strip():
        resultado, msj = datos, f"Mostrando el catálogo completo ({len(datos)} series)."
    else:
        resultado, msj = wrapper_consultar(entrada_busqueda, genero)
    if resultado is None or len(resultado) == 0:
        return pd.DataFrame(), msj, ""
    if len(resultado) > MAX_TARJETAS_CATALOGO:
        msj += f" Se muestran las {MAX_TARJETAS_CATALOGO} primeras en tarjetas; el resto está en la tabla."
    return resultado, msj, tarjetas_html(resultado.head(MAX_TARJETAS_CATALOGO))

# ------------------------------------------
# 7. INTERFAZ GRADIO
# ------------------------------------------
with gr.Blocks(title="WatchWise - Prototipo Sprint 5") as app:
    gr.HTML(CABECERA_HTML)

    with gr.Tab("📚 Catálogo"):
        gr.Markdown("Gestiona el catálogo de series. Las operaciones modifican la base de datos en tiempo real.")
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Añadir Nueva Serie")
                in_titulo = gr.Textbox(label="Título")
                in_genero = gr.Textbox(label="Género")
                in_desc = gr.Textbox(label="Descripción")
                in_val = gr.Number(label="Valoración Inicial", value=0.0)
                btn_añadir = gr.Button("Añadir Serie", variant="primary")
            with gr.Column(scale=1):
                gr.Markdown("### Consultar / Modificar / Eliminar")
                in_busqueda = gr.Textbox(label="ID o Título de la Serie (vacío = ver todo el catálogo)")
                in_gen_buscar = gr.Textbox(label="O buscar por Género")
                with gr.Row():
                    btn_consultar = gr.Button("Buscar")
                    btn_eliminar = gr.Button("Eliminar", variant="stop")
                gr.Markdown("#### Modificar campo (requiere buscar la serie arriba)")
                in_columna = gr.Dropdown(choices=["titulo", "genero", "descripcion", "valoracion"], label="Columna a modificar")
                in_nuevo_valor = gr.Textbox(label="Nuevo Valor")
                btn_modificar = gr.Button("Aplicar Modificación")

        gr.Markdown("### Resultados de la Operación")
        out_mensaje_crud = gr.Textbox(label="Estado del Sistema", interactive=False)
        out_tarjetas_crud = gr.HTML()
        with gr.Accordion("Ver tabla con los detalles", open=False):
            out_tabla_crud = gr.Dataframe(label="Datos de la Serie")

        btn_añadir.click(fn=wrapper_añadir, inputs=[in_titulo, in_genero, in_desc, in_val], outputs=[out_tabla_crud, out_mensaje_crud])
        btn_consultar.click(fn=consultar_con_tarjetas, inputs=[in_busqueda, in_gen_buscar], outputs=[out_tabla_crud, out_mensaje_crud, out_tarjetas_crud])
        btn_modificar.click(fn=wrapper_modificar, inputs=[in_busqueda, in_columna, in_nuevo_valor], outputs=[out_tabla_crud, out_mensaje_crud])
        btn_eliminar.click(fn=wrapper_eliminar, inputs=[in_busqueda], outputs=[out_tabla_crud, out_mensaje_crud])

    with gr.Tab("🎯 Recomendador"):
        gr.Markdown("Elige una serie que te haya gustado y te recomendamos otras parecidas "
                    "por su **trama** (TF-IDF) y su **tono** (VADER).")
        with gr.Row():
            entrada_titulo = gr.Dropdown(choices=titulos_series, value="Game of Thrones", label="Serie que te gustó")
            entrada_alpha = gr.Slider(minimum=0.0, maximum=1.0, value=0.9, step=0.05, label="Peso del contenido (alpha)")
            entrada_n = gr.Slider(minimum=3, maximum=20, value=5, step=1, label="Número de recomendaciones")
        boton_recomendar = gr.Button("🔍 Obtener recomendaciones", variant="primary")
        salida_tarjetas = gr.HTML()
        with gr.Accordion("Ver tabla con los detalles", open=False):
            salida_tabla = gr.Dataframe(label="Series recomendadas")
        boton_recomendar.click(fn=recomendar_tarjetas, inputs=[entrada_titulo, entrada_alpha, entrada_n],
                               outputs=[salida_tarjetas, salida_tabla])

    with gr.Tab("⭐ Valorar y Social"):
        gr.Markdown("Subsistema de Valoración de Ítems **[Nivel Real: Manual CRUD + Automática SVM]** y Funciones Sociales **(simulado)**.")
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Valorar Serie (Manual o Automática)")
                social_usuario = gr.Textbox(label="Usuario", value="Ana")
                social_titulo = gr.Dropdown(choices=titulos_series, value="Game of Thrones", label="Selecciona una Serie")
                social_decision = gr.Radio(choices=["Like", "No Like"], value="Like", label="Valoración Manual")
                social_comentario = gr.Textbox(label="Reseña / Comentario (Español o Inglés)", lines=2,
                                               placeholder="Ej: ¡Me ha encantado, los actores son geniales!")
                with gr.Row():
                    btn_val_manual = gr.Button("Guardar Valoración Manual", variant="primary")
                    btn_val_auto = gr.Button("Predecir Valoración Automática (SVM)")
            with gr.Column(scale=1):
                gr.Markdown("### Gestión de Valoraciones (CRUD) y Red Social")
                filtro_usr = gr.Textbox(label="Filtrar por Usuario (dejar vacío para ver todas)")
                btn_consultar_val = gr.Button("Consultar / Actualizar Tabla")
                id_borrar_val = gr.Number(label="ID de Valoración a eliminar", value=1, precision=0)
                btn_eliminar_val = gr.Button("Eliminar Valoración", variant="stop")
                with gr.Row():
                    btn_wishlist = gr.Button("Añadir a Wishlist (simulado)")
                    btn_compatibilidad = gr.Button("Calcular Compatibilidad (simulado)")

        out_mensaje_social = gr.Textbox(label="Respuesta del Sistema", interactive=False)
        out_tabla_val = gr.Dataframe(label="Base de Datos de Valoraciones", value=consultar_valoraciones())

        btn_val_manual.click(fn=valorar_manual_ui, inputs=[social_usuario, social_titulo, social_decision, social_comentario], outputs=[out_mensaje_social, out_tabla_val])
        btn_val_auto.click(fn=valorar_automatica_ui, inputs=[social_usuario, social_titulo, social_comentario], outputs=[out_mensaje_social, out_tabla_val])
        btn_consultar_val.click(fn=filtrar_val_ui, inputs=[filtro_usr], outputs=out_tabla_val)
        btn_eliminar_val.click(fn=eliminar_val_ui, inputs=[id_borrar_val], outputs=[out_mensaje_social, out_tabla_val])
        btn_wishlist.click(fn=wrapper_wishlist_simulada, inputs=[social_titulo], outputs=out_mensaje_social)
        btn_compatibilidad.click(fn=wrapper_compatibilidad_simulada, inputs=[], outputs=out_mensaje_social)

print("Arrancando la interfaz...", flush=True)
# En Render: escuchar en 0.0.0.0 y en el puerto que indica Render
app.launch(theme=gr.themes.Soft(), server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
