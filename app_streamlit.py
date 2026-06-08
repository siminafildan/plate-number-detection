import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
import easyocr
from PIL import Image
import re
import tempfile

# Configurare pagină
st.set_page_config(
    page_title="Sistem ANPR Inteligent",
    page_icon="🚗",
    layout="wide"
)


# 1. Încărcare modele (Configurate pentru placa video NVIDIA - device=0)
@st.cache_resource
def load_models():
    model = YOLO("best.pt")
    reader = easyocr.Reader(['en'])
    return model, reader


model, reader = load_models()


# Funcție pentru curățarea textului prin Regex
def curata_text_ocr(text_raw):
    text_curat = text_raw.strip().upper()
    text_curat = re.sub(r'[^A-Z0-9]', '', text_curat)
    return text_curat


# 2. Meniu lateral pentru selectarea modului de procesare
st.sidebar.title("⚙️ Setări Aplicație")
mod_procesare = st.sidebar.radio(
    "Alege sursa de intrare:",
    ["Imagine statică", "Fișier Video", "Cameră Live (Webcam)"]
)

st.title("🚗 Sistem Automat de Recunoaștere a Plăcuțelor Auto")
st.markdown(f"Mod curent: **{mod_procesare}** | Tehnologie: YOLOv8 + EasyOCR + CUDA 🚀")

# ==========================================
# MODUL 1: IMAGINE STATICĂ
# ==========================================
if mod_procesare == "Imagine statică":
    uploaded_file = st.file_uploader("Încarcă o imagine", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image_np = np.array(image)

        # Conversii de siguranță pentru formate de culoare
        if len(image_np.shape) == 2:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
        if image_np.shape[2] == 4:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Imagine originală")
            st.image(image, use_container_width=True)

        if st.button("Lansează Detecția pe Imagine"):
            with st.spinner("Se procesează pe GPU..."):
                # Forțăm rularea pe placa video NVIDIA (device=0)
                rezultate = model(image_np, device=0)[0]
                placute_detectate = []

                for box in rezultate.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confidence = float(box.conf[0])
                    zona_placuta = image_np[y1:y2, x1:x2]

                    if zona_placuta.size == 0:
                        continue

                    zona_gri = cv2.cvtColor(zona_placuta, cv2.COLOR_BGR2GRAY)
                    ocr_results = reader.readtext(zona_gri)

                    text_final = "".join([text for (_, text, _) in ocr_results])
                    text_curat = curata_text_ocr(text_final)

                    if not text_curat:
                        text_curat = "NECUNOSCUT"

                    placute_detectate.append({"text": text_curat, "confidence": confidence})

                    cv2.rectangle(image_np, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    cv2.putText(image_np, text_curat, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                with col2:
                    st.subheader("Rezultat Vizual")
                    rezultat_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
                    st.image(rezultat_rgb, use_container_width=True)

                st.subheader("📋 Date Textuale Extrase")
                if len(placute_detectate) == 0:
                    st.warning("Nu s-a detectat nicio plăcuță în această imagine.")
                else:
                    for i, placa in enumerate(placute_detectate, start=1):
                        st.success(f"Plăcuța {i}: **{placa['text']}** (Siguranță YOLO: {placa['confidence']:.2%})")

# ==========================================
# MODUL 2: FIȘIER VIDEO
# ==========================================
elif mod_procesare == "Fișier Video":
    uploaded_video = st.file_uploader("Încarcă un fișier video", type=["mp4", "avi", "mov"])

    if uploaded_video is not None:
        # Streamlit are nevoie de un fișier temporar pe disc pentru a-l citi cu OpenCV
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        cap = cv2.VideoCapture(tfile.name)

        col1, col2 = st.columns([2, 1])
        with col1:
            st.subheader("Rulare Video în Timp Real")
            fereastra_video = st.empty()  # Container gol în care vom schimba cadrele din mers

        with col2:
            st.subheader("Baza de Date Mașini Detectate")
            fereastra_date = st.empty()

        istoric_citiri = {}
        contor_cadre = 0

        if st.button("Pornește Procesarea Video"):
            while cap.isOpened():
                ret, cadru = cap.read()
                if not ret:
                    break

                contor_cadre += 1

                # Tracking optimizat pe GPU NVIDIA
                rezultate = model.track(cadru, persist=True, conf=0.4, verbose=False, device=0)[0]

                if rezultate.boxes is not None and rezultate.boxes.id is not None:
                    boxes = rezultate.boxes.xyxy.int().cpu().tolist()
                    ids = rezultate.boxes.id.int().cpu().tolist()

                    for box, track_id in zip(boxes, ids):
                        x1, y1, x2, y2 = box

                        # Rulăm OCR o dată la 8 cadre pe video pentru corecții dinamice
                        if track_id not in istoric_citiri or contor_cadre % 8 == 0:
                            zona_placuta = cadru[y1:y2, x1:x2]
                            if zona_placuta.size > 0:
                                zona_gri = cv2.cvtColor(zona_placuta, cv2.COLOR_BGR2GRAY)
                                ocr_results = reader.readtext(zona_gri)
                                text_raw = "".join([t for (_, t, _) in ocr_results])
                                text_curat = curata_text_ocr(text_raw)

                                if text_curat and 5 <= len(text_curat) <= 8:
                                    if track_id not in istoric_citiri:
                                        istoric_citiri[track_id] = []
                                    istoric_citiri[track_id].append(text_curat)

                        # Extragere text stabil prin vot majoritar
                        if track_id in istoric_citiri and istoric_citiri[track_id]:
                            from collections import Counter

                            text_de_afisat = Counter(istoric_citiri[track_id]).most_common(1)[0][0]
                        else:
                            text_de_afisat = "Se analizeaza..."

                        cv2.rectangle(cadru, (x1, y1), (x2, y2), (0, 255, 0), 3)
                        cv2.putText(cadru, f"ID {track_id}: {text_de_afisat}", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                # Trimitem cadrul procesat în interfața web Streamlit
                cadru_rgb = cv2.cvtColor(cadru, cv2.COLOR_BGR2RGB)
                fereastra_video.image(cadru_rgb, use_container_width=True)

                # Actualizăm panoul text din dreapta cu rezultatele finale stabile
                text_panou = ""
                for m_id, lista_voturi in istoric_citiri.items():
                    if lista_voturi:
                        final_text = Counter(lista_voturi).most_common(1)[0][0]
                        text_panou += f"🚗 **Masina ID {m_id}**: `{final_text}`\n\n"
                fereastra_date.markdown(text_panou if text_panou else "Nicio plăcuță stabilă încă.")

            cap.release()
            st.success("Procesare video încheiată!")

# ==========================================
# MODUL 3: CAMERĂ LIVE (WEBCAM)
# ==========================================
elif mod_procesare == "Cameră Live (Webcam)":
    st.info("Aplicația va accesa camera web a laptopului. Apăsați butonul de mai jos pentru pornire.")

    col1, col2 = st.columns([2, 1])
    with col1:
        fereastra_live = st.empty()
    with col2:
        st.subheader("Panou Logări Live")
        fereastra_log = st.empty()

    run_cam = st.checkbox("Activează Camera Web")

    if run_cam:
        cap = cv2.VideoCapture(0)  # Deschide camera locală
        istoric_live = {}
        contor_live = 0

        while cap.isOpened() and run_cam:
            ret, cadru = cap.read()
            if not ret:
                st.error("Nu s-a putut accesa fluxul video al camerei.")
                break

            contor_live += 1
            # Oglindim imaginea camerei web ca să pară naturală utilizatorului
            #cadru = cv2.flip(cadru, 1)

            rezultate = model.track(cadru, persist=True, conf=0.4, verbose=False, device=0)[0]

            if rezultate.boxes is not None and rezultate.boxes.id is not None:
                boxes = rezultate.boxes.xyxy.int().cpu().tolist()
                ids = rezultate.boxes.id.int().cpu().tolist()

                for box, track_id in zip(boxes, ids):
                    x1, y1, x2, y2 = box

                    if track_id not in istoric_live or contor_live % 8 == 0:
                        zona_placuta = cadru[y1:y2, x1:x2]
                        if zona_placuta.size > 0:
                            zona_gri = cv2.cvtColor(zona_placuta, cv2.COLOR_BGR2GRAY)
                            ocr_results = reader.readtext(zona_gri)
                            text_raw = "".join([t for (_, t, _) in ocr_results])
                            text_curat = curata_text_ocr(text_raw)

                            if text_curat and 5 <= len(text_curat) <= 8:
                                if track_id not in istoric_live:
                                    istoric_live[track_id] = []
                                istoric_live[track_id].append(text_curat)

                    if track_id in istoric_live and istoric_live[track_id]:
                        from collections import Counter

                        text_de_afisat = Counter(istoric_live[track_id]).most_common(1)[0][0]
                    else:
                        text_de_afisat = "Se analizeaza..."

                    cv2.rectangle(cadru, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    cv2.putText(cadru, f"ID {track_id}: {text_de_afisat}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cadru_rgb = cv2.cvtColor(cadru, cv2.COLOR_BGR2RGB)
            fereastra_live.image(cadru_rgb, use_container_width=True)

            text_log = ""
            for m_id, voturi in istoric_live.items():
                if voturi:
                    from collections import Counter

                    text_log += f"🟢 **ID {m_id}** prezent în cadru: `{Counter(voturi).most_common(1)[0][0]}`\n\n"
            fereastra_log.markdown(text_log if text_log else "Sistemul este gata și așteaptă mașini...")

        cap.release()