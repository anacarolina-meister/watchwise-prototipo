# WatchWise – Prototipo web

WatchWise es un recomendador de series. Eliges una serie que te ha gustado y te recomienda otras parecidas por su trama (TF-IDF sobre la sinopsis) y por su tono (análisis de sentimiento con VADER). También permite gestionar el catálogo y valorar series con Like / No Like, a mano o a partir de un comentario.

**Grupo Neister** · Ana Carolina Meister · Paula Neira González

## Ver el prototipo

El prototipo está publicado en Render:

https://watchwise-prototipo.onrender.com

No hace falta instalar nada, se abre desde el navegador. La primera vez puede tardar unos 50 segundos en cargar, porque el servidor gratuito se apaga cuando no se usa.

## Ficheros

| Fichero | Qué es |
|---|---|
| `app.py` | Código de la interfaz web (Gradio) con el catálogo, el recomendador y la valoración. |
| `requirements.txt` | Librerías que necesita la aplicación. |
| `series_data_clean.csv` | Catálogo de 2.000 series. Parte del *IMDB TV Series Dataset* de Kaggle, con una columna añadida de plataformas disponibles. |

## Ejecutarlo en local

Se necesita Python 3.10 o superior.

```bash
pip install -r requirements.txt
python app.py
```

Después se abre en el navegador la dirección que aparece en la terminal (normalmente http://127.0.0.1:7860).

## Notas

- La traducción de comentarios en español necesita conexión a internet.
- Los cambios en el catálogo y en las valoraciones se guardan solo mientras la aplicación está abierta. Al reiniciarla se pierden, porque no hay base de datos.
- Las opciones «Añadir a Wishlist» y «Calcular compatibilidad» son simuladas: devuelven un mensaje fijo.
- El análisis completo (pruebas, comparación de técnicas y evaluación del clasificador) está en el notebook `Notebook_Neister.ipynb`.
