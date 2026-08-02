import cv2
import re
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from paddleocr import PaddleOCR

# ==========================================================
# CONFIGURACIÓN
# ==========================================================

# Directorio raíz del proyecto
BASE_DIR = Path(__file__).resolve().parent

# Rutas
MODEL_PATH = BASE_DIR / "models" / "best.pt"
OUTPUT_DIR = BASE_DIR / "outputs"

# Crear carpeta de salida si no existe
OUTPUT_DIR.mkdir(exist_ok=True)

# ==========================================================
# CARGA DE MODELOS
# ==========================================================

print("=" * 60)
print("Cargando modelo YOLO...")
model = YOLO(str(MODEL_PATH))

print("Cargando PaddleOCR...")
ocr = PaddleOCR(
    use_angle_cls=True,
    lang="es",
    show_log=False
)

print("Modelos cargados correctamente.")
print("=" * 60)

# ==========================================================
# FUNCIONES DE PREPROCESAMIENTO
# ==========================================================

def aplicar_clahe(imagen):

    lab = cv2.cvtColor(imagen, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    imagen_procesada = cv2.merge((l, a, b))
    imagen_procesada = cv2.cvtColor(
        imagen_procesada,
        cv2.COLOR_LAB2BGR
    )

    return imagen_procesada


def aplicar_apertura_morfologica(imagen, kernel_size=3):

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_size, kernel_size)
    )

    imagen_apertura = cv2.morphologyEx(
        imagen,
        cv2.MORPH_OPEN,
        kernel
    )

    return imagen_apertura


# ==========================================================
# FUNCIONES OCR
# ==========================================================

def leer_placa(recorte):

    if recorte is None:
        return ""

    if recorte.size == 0:
        return ""

    try:

        resultado = ocr.ocr(
            recorte,
            cls=True
        )

        if not resultado:
            return ""

        if resultado[0] is None:
            return ""

        texto = ""

        for linea in resultado[0]:
            texto += linea[1][0] + " "

        return texto.strip().upper()

    except Exception as e:

        print(f"Error OCR: {e}")

        return ""


# ==========================================================
# FUNCIONES AUXILIARES
# ==========================================================

def redimensionar(imagen, ancho=600):

    h, w = imagen.shape[:2]

    escala = ancho / w

    nuevo_ancho = ancho
    nuevo_alto = int(h * escala)

    return cv2.resize(
        imagen,
        (nuevo_ancho, nuevo_alto)
    )


def igualar_altura(img1, img2):

    altura = max(
        img1.shape[0],
        img2.shape[0]
    )

    def completar(img):

        if img.shape[0] == altura:
            return img

        diferencia = altura - img.shape[0]

        return cv2.copyMakeBorder(
            img,
            0,
            diferencia,
            0,
            0,
            cv2.BORDER_CONSTANT,
            value=(255, 255, 255)
        )

    return completar(img1), completar(img2)


def normalizar_texto(texto):

    texto = texto.upper()

    texto = texto.replace(" ", "")

    texto = texto.replace("PERU", "")

    texto = re.sub(
        r"[^A-Z0-9-]",
        "",
        texto
    )

    return texto


def comparar_placa(
    placa_real,
    placa_ocr
):

    return (
        normalizar_texto(placa_real)
        ==
        normalizar_texto(placa_ocr)
    )

# ==========================================================
# DETECCIÓN DE PLACA
# ==========================================================

def detectar_placa(imagen):

    resultado = model(
        imagen,
        verbose=False
    )[0]

    imagen_detectada = resultado.plot()

    recorte = None
    texto = ""
    confianza = 0.0

    # No se detectó ninguna placa
    if len(resultado.boxes) == 0:
        return (
            imagen_detectada,
            recorte,
            texto,
            confianza
        )

    # Obtener la detección con mayor confianza
    indice = int(resultado.boxes.conf.argmax())

    caja = resultado.boxes.xyxy[indice].cpu().numpy()

    confianza = float(
        resultado.boxes.conf[indice]
    )

    x1, y1, x2, y2 = map(int, caja)

    # Evitar salir de la imagen
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(imagen.shape[1], x2)
    y2 = min(imagen.shape[0], y2)

    recorte = imagen[
        y1:y2,
        x1:x2
    ]

    texto = leer_placa(recorte)

    return (
        imagen_detectada,
        recorte,
        texto,
        confianza
    )


# ==========================================================
# CONSTRUCCIÓN DEL PANEL
# ==========================================================

def construir_panel(
    imagen_original,
    imagen_procesada,
    imagen_detectada,
    recorte,
    texto,
    confianza,
    placa_real,
    filtro
):

    ancho = 300

    original = redimensionar(
        imagen_original,
        ancho
    )

    detectada = redimensionar(
        imagen_detectada,
        ancho
    )

    # Segunda imagen (procesada o copia)
    if imagen_procesada is None:

        procesada = original.copy()

        titulo_filtro = "Original"

    else:

        procesada = redimensionar(
            imagen_procesada,
            ancho
        )

        titulo_filtro = filtro

    # Recorte
    if recorte is None:

        recorte = np.zeros_like(original)

        cv2.putText(
            recorte,
            "SIN DETECCION",
            (60, recorte.shape[0] // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    else:

        recorte = redimensionar(
            recorte,
            ancho
        )

    # Igualar alturas
    altura = max(
        original.shape[0],
        procesada.shape[0],
        detectada.shape[0],
        recorte.shape[0]
    )

    def completar(img):

        if img.shape[0] == altura:
            return img

        return cv2.copyMakeBorder(
            img,
            0,
            altura - img.shape[0],
            0,
            0,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0)
        )

    original = completar(original)
    procesada = completar(procesada)
    detectada = completar(detectada)
    recorte = completar(recorte)

    texto_normalizado = normalizar_texto(texto)
    placa_real = normalizar_texto(placa_real)

    coincide = comparar_placa(
        placa_real,
        texto_normalizado
    )

    # ======================================================
    # PANEL DE RESULTADOS
    # ======================================================

    panel_resultado = np.ones(
        (
            altura,
            350,
            3
        ),
        dtype=np.uint8
    ) * 255

    cv2.putText(
        panel_resultado,
        "RESULTADOS",
        (25, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 0),
        2
    )

    cv2.putText(
        panel_resultado,
        "Placa real:",
        (25, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 0, 0),
        2
    )

    cv2.putText(
        panel_resultado,
        placa_real,
        (25, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 0, 0),
        2
    )

    cv2.putText(
        panel_resultado,
        "OCR:",
        (25, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 0, 0),
        2
    )

    ocr_texto = (
        texto_normalizado
        if texto_normalizado
        else "NO SE RECONOCIO TEXTO"
    )

    cv2.putText(
        panel_resultado,
        ocr_texto,
        (25, 255),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 0, 255),
        2
    )

    color = (
        (0, 180, 0)
        if coincide
        else (0, 0, 255)
    )

    mensaje = (
        "SI"
        if coincide
        else "NO"
    )

    cv2.putText(
        panel_resultado,
        f"Coincide: {mensaje}",
        (25, 330),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    cv2.putText(
        panel_resultado,
        "Confianza:",
        (25, 405),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 0, 0),
        2
    )

    cv2.putText(
        panel_resultado,
        f"{confianza:.2f}",
        (25, 440),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 0, 255),
        2
    )

    sub_panel = np.hstack(
        (
            original,
            procesada,
            detectada,
            recorte,
            panel_resultado
        )
    )

    cabecera = np.ones(
        (
            50,
            sub_panel.shape[1],
            3
        ),
        dtype=np.uint8
    ) * 255

    cv2.putText(
        cabecera,
        "Original",
        (80, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2
    )

    cv2.putText(
        cabecera,
        titulo_filtro,
        (ancho + 80, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2
    )

    cv2.putText(
        cabecera,
        "YOLO",
        (2 * ancho + 110, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2
    )

    cv2.putText(
        cabecera,
        "Recorte",
        (3 * ancho + 90, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2
    )

    cv2.putText(
        cabecera,
        "Resultados",
        (4 * ancho + 80, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2
    )

    panel_final = np.vstack(
        (
            cabecera,
            sub_panel
        )
    )

    return panel_final

    # ==========================================================
# FUNCIÓN PRINCIPAL PARA HUGGING FACE
# ==========================================================

def procesar_imagen(imagen):

    """
    Procesa una imagen enviada desde Gradio.

    Parámetros
    ----------
    imagen : numpy.ndarray
        Imagen en formato BGR.

    Retorna
    -------
    numpy.ndarray
        Panel final con los resultados.
    """

    if imagen is None:
        return None

    # ======================================================
    # Obtener una copia para el flujo normal
    # ======================================================

    imagen_original = imagen.copy()

    # ======================================================
    # Flujo Normal
    # ======================================================

    img_det_normal, rec_normal, txt_normal, conf_normal = detectar_placa(
        imagen_original
    )

    panel_normal = construir_panel(
        imagen_original,
        None,
        img_det_normal,
        rec_normal,
        txt_normal,
        conf_normal,
        "",
        "NORMAL"
    )

    # ======================================================
    # Flujo CLAHE
    # ======================================================

    imagen_clahe = aplicar_clahe(
        imagen_original
    )

    img_det_clahe, rec_clahe, txt_clahe, conf_clahe = detectar_placa(
        imagen_clahe
    )

    panel_clahe = construir_panel(
        imagen_original,
        imagen_clahe,
        img_det_clahe,
        rec_clahe,
        txt_clahe,
        conf_clahe,
        "",
        "CLAHE"
    )

    # ======================================================
    # Igualar alturas
    # ======================================================

    panel_normal, panel_clahe = igualar_altura(
        panel_normal,
        panel_clahe
    )

    linea = np.ones(
        (
            panel_normal.shape[0],
            10,
            3
        ),
        dtype=np.uint8
    ) * 255

    panel_final = np.hstack(
        (
            panel_normal,
            linea,
            panel_clahe
        )
    )

    return panel_final

# ==========================================================
# MAIN (PRUEBAS LOCALES)
# ==========================================================

def main():

    print("=" * 60)
    print("Modo de prueba local")
    print("=" * 60)

    imagen_path = BASE_DIR / "images" / "prueba.jpg"

    if not imagen_path.exists():

        print(f"No existe la imagen:\n{imagen_path}")

        return

    imagen = cv2.imread(str(imagen_path))

    if imagen is None:

        print("No fue posible leer la imagen.")

        return

    panel = procesar_imagen(imagen)

    salida = OUTPUT_DIR / "resultado.png"

    cv2.imwrite(
        str(salida),
        panel
    )

    print(f"Resultado guardado en:\n{salida}")


# ==========================================================
# EJECUCIÓN
# ==========================================================

if __name__ == "__main__":

    main()