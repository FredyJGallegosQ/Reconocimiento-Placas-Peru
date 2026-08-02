# 🚗 Reconocimiento de Placas Vehiculares Peruanas

Aplicación desarrollada en **Python** para la detección y reconocimiento automático de placas vehiculares peruanas utilizando **YOLO26n**, **OpenCV** y **PaddleOCR**.

El sistema permite detectar la placa en una imagen, aplicar técnicas de procesamiento digital para mejorar su calidad y reconocer automáticamente el texto de la matrícula.

---

## Características

- Detección de placas mediante YOLO26n.
- Reconocimiento de caracteres mediante PaddleOCR.
- Aplicación de filtros de preprocesamiento:
  - CLAHE
  - Apertura Morfológica
- Comparación entre imagen original e imagen procesada.
- Visualización de:
  - Imagen original
  - Imagen procesada
  - Detección realizada por YOLO
  - Recorte de la placa
  - Texto reconocido
  - Nivel de confianza

---

## Tecnologías utilizadas

- Python
- Ultralytics YOLO26n
- PaddleOCR
- OpenCV
- NumPy
- Gradio

---

## Estructura del proyecto

```
Proyecto/
│
├── app.py
├── demo.py
├── requirements.txt
├── README.md
│
├── models/
│   └── best.pt
│
├── outputs/
│
└── images/
```

---

## Instalación

Clonar el repositorio:

```bash
git clone https://github.com/TU_USUARIO/TU_REPOSITORIO.git

cd TU_REPOSITORIO
```

Instalar las dependencias:

```bash
pip install -r requirements.txt
```

---

## Ejecución local

```bash
python app.py
```

o

```bash
python demo.py
```

---

## Modelo entrenado

El modelo entrenado se encuentra en:

```
models/best.pt
```

El repositorio ya incluye el modelo para realizar inferencia.

---

## Flujo del sistema

```
Imagen

↓

YOLO26n

↓

Detección de placa

↓

Recorte

↓

PaddleOCR

↓

Texto reconocido

↓

Panel de resultados
```

---

## Autor

Fredy Gallegos

Universidad Nacional de San Antonio Abad del Cusco (UNSAAC)

Ingeniería Informática y de Sistemas

---

## Licencia

Este proyecto tiene fines académicos.