import os
import cv2
import gradio as gr

from demo import procesar_imagen


def ejecutar(imagen):

    if imagen is None:
        return None

    # Gradio entrega RGB
    imagen_bgr = cv2.cvtColor(
        imagen,
        cv2.COLOR_RGB2BGR
    )

    resultado = procesar_imagen(imagen_bgr)

    # OpenCV trabaja en BGR
    resultado = cv2.cvtColor(
        resultado,
        cv2.COLOR_BGR2RGB
    )

    return resultado


demo = gr.Interface(
    fn=ejecutar,
    inputs=gr.Image(
        type="numpy",
        label="Seleccione una imagen"
    ),
    outputs=gr.Image(
        type="numpy",
        label="Resultado"
    ),
    title="Reconocimiento de Placas Vehiculares Peruanas",
    description=(
        "Detección mediante YOLO26n y "
        "reconocimiento con PaddleOCR."
    )
)


if __name__ == "__main__":

    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 10000)),
        show_error=True
    )