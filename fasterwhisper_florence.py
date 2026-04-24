import cv2
import os
from faster_whisper import WhisperModel
from deep_translator import GoogleTranslator
from transformers import AutoProcessor, AutoModelForCausalLM
from PIL import Image
import torch

# 1. CONFIGURACIÓN INICIAL
video_file = "ADT-Tool.mp4"

if not os.path.exists(video_file):
    print("¡Archivo no encontrado!")
    exit()

print("Cargando modelos...")
# whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
translator = GoogleTranslator(source='auto', target='es')

florence_model = AutoModelForCausalLM.from_pretrained("microsoft/Florence-2-base", trust_remote_code=True, revision="refs/pr/6", attn_implementation="eager")
florence_processor = AutoProcessor.from_pretrained("microsoft/Florence-2-base", trust_remote_code=True, revision="refs/pr/6")
florence_model.eval()
print("Modelos listos.\n")

def run_florence(image, task_prompt):
    inputs = florence_processor(text=task_prompt, images=image, return_tensors="pt")
    with torch.no_grad():
        generated_ids = florence_model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3
        )
    generated_text = florence_processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    return florence_processor.post_process_generation(generated_text, task=task_prompt, image_size=(image.width, image.height))

def describir_frame(frame):
    imagen = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    resultado = run_florence(imagen, "<DETAILED_CAPTION>")
    descripcion_en = resultado.get("<DETAILED_CAPTION>", "")
    return translator.translate(descripcion_en) if descripcion_en else ""

# 2. FASE DE AUDIO (TRANSCRIPCIÓN Y TRADUCCIÓN)
# print("\n--- PASO 1: ESCUCHANDO Y TRADUCIENDO ---")
# segments, info = whisper_model.transcribe(
#     video_file,
#     beam_size=10,
#     patience=2.0,
#     vad_filter=True
# )

# print(f"Idioma detectado: {info.language.upper()}")

# for segment in segments:
#     texto_es = translator.translate(segment.text)
#     print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {texto_es}")

# print("-" * 30)

# 3. FASE DE VIDEO (ANÁLISIS VISUAL SALTANDO FRAMES)
print("\n--- PASO 2: ANALIZANDO VIDEO (1 FRAME POR SEGUNDO) ---")
cap = cv2.VideoCapture(video_file)
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duracion_segundos = total_frames / fps

def formato_tiempo(segundos):
    m = int(segundos // 60)
    s = int(segundos % 60)
    return f"{m:02d}:{s:02d}"

segundo_actual = 0
descripcion_anterior = ""

while segundo_actual < duracion_segundos:
    frame_id = int(segundo_actual * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ret, frame = cap.read()

    if not ret:
        break

    descripcion = describir_frame(frame)
    if descripcion and descripcion != descripcion_anterior:
        print(f"[{formato_tiempo(segundo_actual)}] {descripcion}")
        descripcion_anterior = descripcion

    segundo_actual += 1

cap.release()
print("\n--- PROCESO FINALIZADO ---")
