"""
train.py
Script para entrenar YOLOv8 localmente usando el dataset de la grúa.
"""
import torch
from ultralytics import YOLO

def main():
    # Detectar automáticamente si tu máquina tiene tarjeta de video NVIDIA para acelerar
    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"--- Iniciando entrenamiento en: {device.upper()} ---")

    # Cargar el modelo base ligero para que corra rápido en la grúa
    model = YOLO("yolov8n.pt")

    # Ejecutar el fine-tuning
    model.train(
        data="datasets/data.yaml",
        epochs=100,
        imgsz=640,
        device=device,
        workers=2,
        project="models",
        name="crane_yolo_mvp_v2",
        # Regularización para reducir overfitting
        dropout=0.2,
        weight_decay=0.001,
        # Aumentación agresiva para forzar generalización
        hsv_h=0.02,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15,
        translate=0.15,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
    )
    print("--- ¡Entrenamiento Finalizado con Éxito! ---")

if __name__ == "__main__":
    main()