from ultralytics import YOLO

if __name__ == '__main__':
    # 1. Încărcăm un model de bază (YOLOv8 nano - este mic, rapid și perfect pentru laptopuri)
    # Prima dată când rulezi, PyCharm va descărca automat acest fișier 'yolov8n.pt' de pe internet.
    model = YOLO('yolov8n.pt')

    # 2. Pornim antrenarea pe setul tău de date
    # data='data.yaml' îi spune rețelei unde sunt pozele și etichetele tale
    # epochs=20 înseamnă că rețeaua va trece de 20 de ori prin toate pozele ca să învețe
    # imgsz=640 este dimensiunea standard la care vor fi redimensionate imaginile
    model.train(data='data.yaml', epochs=20, imgsz=640, device='cpu')

