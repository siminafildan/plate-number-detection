import cv2
from ultralytics import YOLO
import easyocr
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import re

# 1. Inițializăm modelele
model = YOLO('best.pt')
reader = easyocr.Reader(['en'])

# Creăm un Executor pentru a rula EasyOCR pe alt nucleu (să nu înghețe camera)
executor = ThreadPoolExecutor(max_workers=4)

# 2. Deschidem camera web live
cale_video = 0  # 0 înseamnă camera web a laptopului
cap = cv2.VideoCapture(cale_video)

# Structuri pentru sistemul de votare și re-evaluare dinamică
istoric_citiri = {}
taskuri_ocr = {}
contor_cadre = 0
frecventa_ocr = 8  # Se uită din nou la plăcuță la fiecare 8 cadre pentru a o corecta

print("🎥 Cameră pornită. Sistemul de votare va corecta textul în timp real... Apasă 'Q' pentru oprire.")

# Fereastră inteligentă adaptabilă
cv2.namedWindow("Detectie si Tracking Video Live", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Detectie si Tracking Video Live", 960, 540)


# Funcția care curăță textul în fundal
def ruleaza_ocr_in_fundal(zona_decupata):
    zona_gri = cv2.cvtColor(zona_decupata, cv2.COLOR_BGR2GRAY)
    ocr_results = reader.readtext(zona_gri)
    text_final = "".join([text for (bbox, text, prob) in ocr_results])

    # Curățăm textul: litere mari și eliminăm simboluri ciudate/puncte/cratime
    text_curat = text_final.strip().upper()
    text_curat = re.sub(r'[^A-Z0-9]', '', text_curat)
    return text_curat


while cap.isOpened():
    ret, cadru = cap.read()
    if not ret:
        print("Eroare: Nu se poate accesa camera.")
        break

    contor_cadre += 1

    # 3. Rulezi DETECȚIA + TRACKING pe placa video NVIDIA (device=0)
    rezultate = model.track(cadru, persist=True, conf=0.4, verbose=False, device=0)[0]

    if rezultate.boxes is not None and rezultate.boxes.id is not None:
        boxes = rezultate.boxes.xyxy.int().cpu().tolist()
        ids = rezultate.boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = box

            # OPTIMIZARE RE-EVALUARE: Trimitem la OCR dacă e ID nou SAU o dată la 8 cadre pentru corecție
            if track_id not in taskuri_ocr and (contor_cadre % frecventa_ocr == 0 or track_id not in istoric_citiri):
                zona_placuta = cadru[y1:y2, x1:x2]
                if zona_placuta.size > 0:
                    taskuri_ocr[track_id] = executor.submit(ruleaza_ocr_in_fundal, zona_placuta.copy())

            # Verificăm dacă thread-ul de OCR a terminat citirea
            if track_id in taskuri_ocr and taskuri_ocr[track_id].done():
                try:
                    text_detectat = taskuri_ocr[track_id].result()
                    # Acceptăm doar texte ce pot fi plăcuțe reale (între 5 și 8 caractere)
                    if text_detectat and 5 <= len(text_detectat) <= 8:
                        if track_id not in istoric_citiri:
                            istoric_citiri[track_id] = []
                        istoric_citiri[track_id].append(text_detectat)
                except Exception:
                    pass
                del taskuri_ocr[track_id]

            # LOGICA DE VOTARE: Extragem cel mai des întâlnit text de până acum
            istoric_masina = istoric_citiri.get(track_id, [])
            if istoric_masina:
                cel_mai_votat_text = Counter(istoric_masina).most_common(1)[0][0]
                text_de_afisat = cel_mai_votat_text
            else:
                text_de_afisat = "Se analizeaza..."

            # 4. Desenăm pe video chenarul și textul optimizat
            cv2.rectangle(cadru, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(cadru, f"ID {track_id}: {text_de_afisat}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # 5. Afișăm cadrul live
    cv2.imshow("Detectie si Tracking Video Live", cadru)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Închidem totul curat
executor.shutdown()
cap.release()
cv2.destroyAllWindows()
print("Procesare cameră finalizată.")