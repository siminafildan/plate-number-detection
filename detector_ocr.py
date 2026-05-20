import cv2
from ultralytics import YOLO
import easyocr

# 1. Inițializăm modelele (Varianta simplă și sfântă)
model = YOLO('best.pt')
reader = easyocr.Reader(['en'])

# 2. Încărcăm poza din calculator
cale_poza = r'New folder/dataset/test/images/rb_IMG_20240813_111705_jpg.rf.035ace6d4cd67c7832ba945ec419e332.jpg'
imagine = cv2.imread(cale_poza)

if imagine is None:
    print(f"Eroare: Nu am găsit poza la calea {cale_poza}.")
else:
    # 3. Detecția YOLO
    rezultate = model(imagine)[0]

    # 4. Trecem prin plăcuțele detectate
    for box in rezultate.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        procent_siguranta = box.conf[0].item()

        print(f"Plăcuță detectată cu o siguranță de: {procent_siguranta:.2f}")

        # TĂIETURA (Așa cum a fost prima dată)
        zona_placuta = imagine[y1:y2, x1:x2]

        # Transformare simplă în gri
        zona_gri = cv2.cvtColor(zona_placuta, cv2.COLOR_BGR2GRAY)

        # Trimitem la EasyOCR exact bucata brută
        ocr_results = reader.readtext(zona_gri)

        # Colectăm textul așa cum îl vede OCR-ul, fără filtre inventate de mine
        text_final = ""
        for (bbox, text, prob) in ocr_results:
            text_final += text + " "

        print(f"Text citit de OCR: {text_final.strip()}")

        # Desenăm chenarul verde și textul pe imagine
        cv2.rectangle(imagine, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(imagine, text_final.strip(), (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # 5. Salvăm rezultatul ca să îl vezi în folderul din stânga în PyCharm
    cv2.imwrite('rezultat_final.jpg', imagine)
    print("Poza a fost salvată ca 'rezultat_final.jpg'. O poți deschide din PyCharm!")

    # 6. Încercăm afișarea pop-up
    try:
        cv2.imshow("Rezultat Validare", imagine)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception as e:
        pass