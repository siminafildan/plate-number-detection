import cv2
from ultralytics import YOLO
import easyocr
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

# 1. Inițializăm modelele
model = YOLO('best.pt')
reader = easyocr.Reader(['en'])
executor = ThreadPoolExecutor(max_workers=4)

cale_video = 'trafic7.mp4'
cap = cv2.VideoCapture(cale_video)

# 🔴 SCHIMBARE DE LOGICĂ: În loc de un singur text, salvăm o LISTĂ de citiri pentru fiecare ID
istoric_citiri = {}
taskuri_ocr = {}
contor_cadre = 0
frecventa_ocr = 6  # Trimitem la OCR o dată la 6 cadre, ca să prindem mașina în diverse poziții

print("🚗 Sistem de votare activat. Numerele se vor corecta pe măsură ce mașinile se apropie...")

cv2.namedWindow("Detectie si Tracking Video Live", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Detectie si Tracking Video Live", 960, 540)

def ruleaza_ocr_in_fundal(zona_decupata):
    zona_gri = cv2.cvtColor(zona_decupata, cv2.COLOR_BGR2GRAY)
    ocr_results = reader.readtext(zona_gri)
    text_final = "".join([text for (bbox, text, prob) in ocr_results])
    return text_final.strip().upper()

while cap.isOpened():
    ret, cadru = cap.read()
    if not ret:
        break

    contor_cadre += 1

    # Rulăm tracking pe placa video NVIDIA (device=0)
    rezultate = model.track(cadru, persist=True, conf=0.4, verbose=False, device=0)[0]

    if rezultate.boxes is not None and rezultate.boxes.id is not None:
        boxes = rezultate.boxes.xyxy.int().cpu().tolist()
        ids = rezultate.boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = box

            # 🔴 DACĂ E MOMENTUL VIZAT, mai trimitem o dată la OCR (chiar dacă am mai citit-o)
            if track_id not in taskuri_ocr and (contor_cadre % frecventa_ocr == 0 or track_id not in istoric_citiri):
                zona_placuta = cadru[y1:y2, x1:x2]
                if zona_placuta.size > 0:
                    taskuri_ocr[track_id] = executor.submit(ruleaza_ocr_in_fundal, zona_placuta.copy())

            # Verificăm dacă s-a terminat procesarea din fundal
            if track_id in taskuri_ocr and taskuri_ocr[track_id].done():
                try:
                    text_detectat = taskuri_ocr[track_id].result()
                    # Filtrăm zgomotul (o plăcuță românească validă are măcar 5 caractere)
                    if text_detectat and len(text_detectat) >= 5:
                        if track_id not in istoric_citiri:
                            istoric_citiri[track_id] = []
                        istoric_citiri[track_id].append(text_detectat)
                except Exception:
                    pass
                del taskuri_ocr[track_id]

            # 🔴 LOGICA DE VOTARE: Alegem cel mai frecvent text din istoric pentru această mașină
            istoric_masina = istoric_citiri.get(track_id, [])
            if istoric_masina:
                # Counter ne spune care text a apărut de cele mai multe ori
                cel_mai_votat_text = Counter(istoric_masina).most_common(1)[0][0]
                text_de_afisat = cel_mai_votat_text
            else:
                text_de_afisat = f"Placuta #{track_id} (Se apropie...)"

            # 4. Desenăm pe video
            cv2.rectangle(cadru, (x1, y1), (x2, y2), (0, 255, 0), 4)
            cv2.putText(cadru, f"ID {track_id}: {text_de_afisat}", (x1, y1 - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    cv2.imshow("Detectie si Tracking Video Live", cadru)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

executor.shutdown()
cap.release()
cv2.destroyAllWindows()