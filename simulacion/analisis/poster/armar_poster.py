"""Llena la plantilla del póster (Feria Transforma, 70 x 100 cm) con los textos y figuras de esta carpeta.

    python armar_poster.py <plantilla.pptx> [salida.pptx]      (requiere python-pptx)

Conserva el formato de la plantilla (Poppins, color, interlineado): reemplaza el texto de cada cuadro, quita los
recuadros vacíos y las gráficas de ejemplo, y coloca las figuras manteniendo su proporción.
"""
import copy
import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Cm

HERE = Path(__file__).resolve().parent
src = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "poster_senecabot.pptx"

prs = Presentation(src)
slide = prs.slides[0]
por_id = {sh.shape_id: sh for sh in slide.shapes}

# ---- quitar recuadros vacíos (grupos 11, 19, 21, 37, 45) y gráficas de ejemplo (29, 30) ----
for sid in (11, 19, 21, 37, 45, 29, 30):
    sh = por_id[sid]
    for rid in sh._element.xpath(".//a:blip/@r:embed"):
        slide.part.drop_rel(rid)
    sh._element.getparent().remove(sh._element)


def texto(sid, partes, x=None, y=None, w=None):
    """partes: lista de (texto, negrita). Copia el formato del primer run de la plantilla."""
    sh = por_id[sid]
    tf = sh.text_frame
    p0 = tf.paragraphs[0]
    r0 = p0.runs[0]._r
    for p in tf.paragraphs[1:]:
        p._p.getparent().remove(p._p)
    for r in list(p0._p.iterchildren("{*}r", "{*}br", "{*}fld")):
        p0._p.remove(r)
    end = p0._p.find("{*}endParaRPr")
    for t, negrita in partes:
        r = copy.deepcopy(r0)
        # espacio no separable entre número y unidad, y tras ≤ (que no se corten en dos líneas)
        t = re.sub(r"(\d) (?=(m/s|N·m|kg|rpm|%))", "\\1\u00a0", t).replace("≤ ", "≤\u00a0")
        r.find("{*}t").text = t
        rpr = r.find("{*}rPr")
        if negrita:
            rpr.set("b", "1")
        elif "b" in rpr.attrib:
            del rpr.attrib["b"]
        if end is not None:
            end.addprevious(r)
        else:
            p0._p.append(r)
    if x is not None: sh.left = Cm(x)
    if y is not None: sh.top = Cm(y)
    if w is not None: sh.width = Cm(w)
    return sh


def imagen(nombre, x, y, w=None, h=None, alt=""):
    """Coloca la figura con su proporción dentro de la caja (x, y, w, h) [cm], centrada horizontalmente."""
    pic = slide.shapes.add_picture(str(HERE / nombre), Cm(x), Cm(y))
    ar = pic.height / pic.width
    ww = w if h is None else min(w, h / ar)
    pic.width, pic.height = Cm(ww), Cm(ww * ar)
    pic.left = Cm(x + (w - ww) / 2)
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    pic.name = Path(nombre).stem
    return pic


# ---- INTRODUCCIÓN ----
texto(75, [("SenecaBot es un robot cuadrúpedo bioinspirado en una cabra. Un trabajo previo le enseñó a caminar por "
            "aprendizaje por refuerzo a partir de una captura de movimiento de un animal real. El objetivo de este "
            "trabajo es conseguir una marcha que el robot físico pueda ejecutar; para esto se diseñan juntos el "
            "mecanismo de la pata y la definición de los actuadores.", False)])
imagen("frames_final/vista_diagonal.png", 3.7, 37.3, 21.9, 12.6, "Render de SenecaBot caminando en MuJoCo")

# ---- METODOLOGÍA ----
texto(77, [("La marcha de una oveja se adaptó a la pata RR «A par» a ", False), ("0.70 m/s", True),
           (" con apoyo largo. La política se entrenó con ", False), ("PPO", True),
           (" imitándola, en un simulador con el motor identificado, sus límites y las masas reales.", False)],
      x=33.3, y=24.9, w=17.0)
imagen("fig_altura_pie_fr_br.png", 51.0, 24.5, 17.0, 12.2,
       "Altura del pie FR y BR: referencia estirada contra referencia de apoyo largo")
imagen("fig_flujo_metodologia.png", 33.3, 37.2, 34.6, 13.0, "Diagrama de flujo de la metodología")

# ---- RESULTADOS ----
texto(79, [("El agente final camina ", False), ("sin caídas a 0.66 m/s", True), (" (94 % de la referencia) con ", False),
           ("7.2°", True), (" de error en rodilla y tobillo. Con los límites del motor la marcha bajó al 72 %; hacer "
                            "rígidos los lazos del mecanismo la recuperó.", False)],
      x=3.5, y=55.9, w=23.4)
imagen("grilla_ciclo_final.png", 2.6, 64.8, 25.2, 9.0, "Seis instantes de un ciclo de marcha del agente final")
imagen("fig_evolucion_agentes.png", 2.6, 74.2, 25.2, 10.6, "Velocidad y error por etapa de entrenamiento")
texto(80, [("Con un PD numéricamente estable, los 8 motores X4-36-L trabajan a ", False), ("3.4–5.8 N·m RMS", True),
           (", menos de la mitad de su par nominal (10.5 N·m), y exceden la curva medida del fabricante solo el ",
            False), ("1 %", True), (" del tiempo.", False)],
      x=3.5, y=85.6, w=23.4)

# ---- DISCUSIÓN ----
texto(82, [("Cada límite real del motor costó desempeño hasta corregir la simulación. Con el motor limitado a su "
            "curva medida (≤ 83 rpm) el robot camina igual. Dimensionar por el pico pedía ", False),
           ("11.5 kg", True), ("; simular con la política, ", False), ("6.8 kg", True), (".", False)],
      x=33.3, y=55.9, w=16.6)
imagen("fig_envolvente_x436.png", 50.4, 55.8, 18.0, 15.9, "Puntos de operación de los motores contra la curva del X4-36-L")

# ---- CONCLUSIÓN ----
texto(72, [("Se aprendió en simulación una marcha estable con un modelo realista del actuador: ", False),
           ("8 motores X4-36-L bastan", True), (" para un robot de 6.8 kg a 0.66 m/s. Sigue validar la inercia del "
                                               "rotor y llevar la política al prototipo.", False)],
      x=33.3, y=79.9, w=15.4)
imagen("fig_masa_criterio.png", 49.4, 80.0, 19.6, 13.6, "Masa del robot según el diseño y el criterio de selección")

prs.save(out)
print("listo:", out)
