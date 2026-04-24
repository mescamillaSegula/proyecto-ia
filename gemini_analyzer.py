import os
import time
from google import genai

# --- CONFIGURACIÓN ---
video_file = "test_30s.mp4"
GEMINI_API_KEY = "AIzaSyBmuQ399doLTh4YMnIiOv5H_6StqsQa8Jo"

if not os.path.exists(video_file):
    print("Archivo no encontrado")
    exit()

client = genai.Client(api_key=GEMINI_API_KEY)

# --- SUBIR EL VIDEO ---
print("Subiendo video a Gemini...")
archivo = client.files.upload(file=video_file)
print(f"Video subido: {archivo.name}")

# Esperamos a que Gemini procese el video
print("Procesando video...")
while archivo.state.name == "PROCESSING":
    time.sleep(5)
    archivo = client.files.get(name=archivo.name)

if archivo.state.name == "FAILED":
    print("Error al procesar el video.")
    exit()

print("Video listo.\n")

# --- ANALIZAR CON GEMINI ---
prompt = """
Analiza este video y devuelve DOS secciones bien separadas:

SECCIÓN 1 - TRANSCRIPCIÓN Y TRADUCCIÓN:
Transcribe todo lo que se dice en el video y tradúcelo al español.
Formato: [00:00 --> 00:00] texto traducido

SECCIÓN 2 - ANÁLISIS VISUAL:
Describe en español qué está haciendo el operario en cada momento.
Si está interactuando con una pantalla o software, indica:
- En qué menú o pantalla está
- Qué acción realiza (click, selección, navegación...)
- Qué información relevante se ve en pantalla
Agrupa acciones similares en un mismo intervalo, no repitas lo mismo cada segundo.
Formato: [00:00 --> 00:00] descripción de la acción
"""

print("--- ANALIZANDO VIDEO ---\n")
respuesta = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=[prompt, archivo]
)
print(respuesta.text)

# --- ELIMINAR EL VIDEO DE GEMINI (liberar espacio) ---
client.files.delete(name=archivo.name)
print("\n--- PROCESO FINALIZADO ---")
