import gradio as gr
from demo import procesar_imagen


def ejecutar(imagen):

    if imagen is None:
        return None

    resultado = procesar_imagen(imagen)

    return resultado


demo = gr.Interface(
    fn=ejecutar,
    inputs=gr.Image(type="numpy", label="Imagen"),
    outputs=gr.Image(type="numpy", label="Resultado"),
    title="Reconocimiento de Placas Vehiculares",
    description=(
        "Detección de placas mediante YOLO26n y "
        "reconocimiento de caracteres utilizando PaddleOCR."
    ),
    allow_flagging="never"
)


if __name__ == "__main__":
    demo.launch()