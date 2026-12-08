import os
import zipfile
import shutil
import asyncio
import urllib.request
import gdown
import edge_tts
import gradio as gr
from rvc_engine import CleanRVC

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

rvc = CleanRVC()

# Список голосов для TTS
TTS_VOICES = {
    "Русский — Светлана (Женский)": "ru-RU-SvetlanaNeural",
    "Русский — Дмитрий (Мужской)": "ru-RU-DmitryNeural",
    "Русский — Дарья (Женский)": "ru-RU-DariyaNeural",
    "English — Jenny (Female)": "en-US-JennyNeural",
    "English — Guy (Male)": "en-US-GuyNeural",
    "English — Aria (Female)": "en-US-AriaNeural",
    "Українська — Поліна (Жіночий)": "uk-UA-PolinaNeural",
    "Українська — Остап (Чоловічий)": "uk-UA-OstapNeural",
    "日本語 — Nanami (Female)": "ja-JP-NanamiNeural",
}

def get_models_list():
    models = []
    for root, _, files in os.walk("models"):
        for f in files:
            if f.endswith(".pth"):
                models.append(os.path.join(root, f))
    return models

def find_index_for_pth(pth_path):
    if not pth_path:
        return None
    folder = os.path.dirname(pth_path)
    for f in os.listdir(folder):
        if f.endswith(".index"):
            return os.path.join(folder, f)
    return None

def extract_zip(zip_path, model_name="custom_model"):
    target_dir = os.path.join("models", model_name)
    os.makedirs(target_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(target_dir)
    models = get_models_list()
    latest = models[-1] if models else None
    return gr.Dropdown(choices=models, value=latest), f"Готово! Найдено моделей: {len(models)}"

# 1. Загрузка по ссылке
def import_from_url(url, name):
    if not url:
        return gr.update(), "Вставь ссылку!"
    name = name.strip() or "url_model"
    zip_path = f"models/{name}.zip"
    try:
        if "https://google.com" in url:
            gdown.download(url, zip_path, quiet=False, fuzzy=True)
        else:
            urllib.request.urlretrieve(url, zip_path)
        return extract_zip(zip_path, name)
    except Exception as e:
        return gr.update(), f"Ошибка скачивания: {e}"

# 2. Загрузка ZIP
def import_from_zip(zip_file):
    if zip_file is None:
        return gr.update(), "Выбери ZIP-файл!"
    name = os.path.splitext(os.path.basename(zip_file))[0]
    return extract_zip(zip_file, name)

# 3. Загрузка PTH + INDEX вручную
def import_manual(pth_file, index_file, name):
    if pth_file is None:
        return gr.update(), "Обязательно загрузи .pth файл!"
    name = name.strip() or os.path.splitext(os.path.basename(pth_file))[0]
    target_dir = os.path.join("models", name)
    os.makedirs(target_dir, exist_ok=True)
    
    dest_pth = os.path.join(target_dir, os.path.basename(pth_file))
    shutil.copy(pth_file, dest_pth)
    if index_file is not None:
        shutil.copy(index_file, os.path.join(target_dir, os.path.basename(index_file)))
        
    models = get_models_list()
    return gr.Dropdown(choices=models, value=dest_pth), f"Модель {name} сохранена!"

# Генерация TTS (Шаг 1)
async def _run_tts(text, voice_key, rate):
    voice = TTS_VOICES[voice_key]
    rate_str = f"{rate:+d}%"
    out_file = "outputs/tts_base.mp3"
    communicate = edge_tts.Communicate(text, voice, rate=rate_str)
    await communicate.save(out_file)
    return out_file

def generate_tts(text, voice_key, rate):
    if not text.strip():
        return None
    return asyncio.run(_run_tts(text, voice_key, rate))

# Универсальная функция запуска RVC (Шаг 2)
def process_rvc(audio_path, pth_path, pitch, index_rate):
    if not audio_path:
        raise gr.Error("Сначала запиши, загрузи или сгенерируй аудио!")
    if not pth_path or not os.path.exists(pth_path):
        raise gr.Error("Сначала выбери или загрузи RVC модель (.pth)!")
    
    index_path = find_index_for_pth(pth_path)
    out_wav = "outputs/rvc_result.wav"
    return rvc.convert(audio_path, pth_path, index_path, int(pitch), float(index_rate), out_wav)

# Интерфейс
with gr.Blocks(title="RVC Wonderline", theme=gr.themes.Soft()) as app:
    gr.Markdown("## 🎙️ RVC Wonderline — Бесплатная студия озвучки")
    
    with gr.Row():
        active_model = gr.Dropdown(label="Активная модель RVC (.pth)", choices=get_models_list(), interactive=True)
        refresh_btn = gr.Button("🔄 Обновить список", scale=0)
    status_box = gr.Textbox(label="Статус", interactive=False)
    refresh_btn.click(lambda: gr.Dropdown(choices=get_models_list()), outputs=active_model)

    gr.Markdown("### 1. Импорт модели")
    with gr.Tabs():
        with gr.Tab("🔗 По ссылке"):
            url_in = gr.Textbox(label="Прямая ссылка на .zip (HuggingFace или Google Drive)")
            url_name = gr.Textbox(label="Название модели (необязательно)", placeholder="my_voice")
            url_btn = gr.Button("Скачать и распаковать", variant="primary")
            url_btn.click(import_from_url, [url_in, url_name], [active_model, status_box])

        with gr.Tab("📦 Через .ZIP"):
            zip_in = gr.File(label="Загрузи архив модели (.zip)", file_types=[".zip"])
            zip_btn = gr.Button("Распаковать архив", variant="primary")
            zip_btn.click(import_from_zip, [zip_in], [active_model, status_box])

        with gr.Tab("📁 Вручную (.pth + .index)"):
            pth_in = gr.File(label="Файл модели (.pth)", file_types=[".pth"])
            idx_in = gr.File(label="Файл индекса (.index) — необязательно", file_types=[".index"])
            man_name = gr.Textbox(label="Название папки модели")
            man_btn = gr.Button("Сохранить модель", variant="primary")
            man_btn.click(import_manual, [pth_in, idx_in, man_name], [active_model, status_box])

    gr.Markdown("### 2. Озвучка")
    with gr.Row():
        pitch_slider = gr.Slider(-12, 12, value=0, step=1, label="Высота тона (Pitch / Transpose)")
        index_slider = gr.Slider(0.0, 1.0, value=0.75, step=0.05, label="Сила акцента (Index Rate)")

    with gr.Tabs():
        with gr.Tab("🗣️ Через TTS (Текст -> Диктор -> Модель)"):
            tts_text = gr.Textbox(label="Текст для озвучки", lines=3, placeholder="Привет! Это проверка моего голоса...")
            with gr.Row():
                tts_voice = gr.Dropdown(label="Голос диктора", choices=list(TTS_VOICES.keys()), value="Русский — Светлана (Женский)")
                tts_rate = gr.Slider(-50, 50, value=0, step=5, label="Скорость речи диктора (%)")
            tts_step1_btn = gr.Button("Шаг 1: Озвучить диктором")
            tts_audio = gr.Audio(label="Голос диктора (предпрослушка)", type="filepath")
            tts_step2_btn = gr.Button("Шаг 2: Преобразовать голосом RVC", variant="primary")
            tts_rvc_out = gr.Audio(label="Готовый результат RVC (нажми на 3 точки или иконку скачивания)", type="filepath")

            tts_step1_btn.click(generate_tts, [tts_text, tts_voice, tts_rate], tts_audio)
            tts_step2_btn.click(process_rvc, [tts_audio, active_model, pitch_slider, index_slider], tts_rvc_out)

        with gr.Tab("🎤 Запись с микрофона"):
            mic_audio = gr.Audio(sources=["microphone"], type="filepath", label="Запиши свой голос")
            mic_btn = gr.Button("Преобразовать запись в RVC", variant="primary")
            mic_rvc_out = gr.Audio(label="Готовый результат RVC", type="filepath")
            mic_btn.click(process_rvc, [mic_audio, active_model, pitch_slider, index_slider], mic_rvc_out)

        with gr.Tab("🎵 Из аудиофайла (MP3 / WAV)"):
            file_audio = gr.Audio(sources=["upload"], type="filepath", label="Загрузи MP3 или WAV файл")
            file_btn = gr.Button("Преобразовать файл в RVC", variant="primary")
            file_rvc_out = gr.Audio(label="Готовый результат RVC", type="filepath")
            file_btn.click(process_rvc, [file_audio, active_model, pitch_slider, index_slider], file_rvc_out)

app.launch(share=True)
