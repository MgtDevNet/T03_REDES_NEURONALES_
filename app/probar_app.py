"""Pruebas de la app sin abrir el navegador (Streamlit AppTest).

Uso, desde la raíz del repositorio:
    python app/probar_app.py
"""

import json
import sys
import tempfile
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP.parent))  # raíz del repositorio


def crear_modulo2_falso(base):
    """Archivos del módulo 2 con el MISMO formato que genera su evaluate_cnn.py, pero con una CNN
    diminuta de pesos al azar. Solo sirve para probar la página; nunca se sube al repositorio."""
    import numpy as np
    import torch
    from PIL import Image
    from modulo2_conduccion.src.modelos import CLASSES, build_model, resize_side
    p = {"arch": "scratch", "width": 4, "depth": 2, "dropout": 0.1, "size": 64}
    torch.manual_seed(0)
    for sub in ("models", "configs", "results", "data/processed/ejemplos"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    torch.save({"params": p, "classes": CLASSES, "state_dict": build_model(p, pretrained=False).state_dict()},
               base / "models" / "falso.pt")
    (base / "models" / "metadata.json").write_text(json.dumps({
        "clases": CLASSES, "tamano_entrada": [64, 64], "redimension_lado_corto": resize_side(64),
        "archivo": "falso.pt", "params": p}), encoding="utf-8")
    (base / "configs" / "alertas.yaml").write_text(
        "clases_con_alerta: [texting_phone, talking_phone, other_activities]\numbral_recomendado: 0.42\n"
        "justificacion: prueba\n", encoding="utf-8")
    filas = ["umbral,falsas_alarmas,no_detectadas,falsas_alarmas_x1000,no_detectadas_x1000"]
    filas += [f"{t / 100:.2f},{100 - t},{t},{10 * (100 - t)},{10 * t}" for t in range(0, 101)]
    (base / "results" / "umbrales.csv").write_text("\n".join(filas), encoding="utf-8")
    rng = np.random.default_rng(0)
    for nombre in ("texting_phone_1", "safe_driving_1"):
        Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)).save(base / "data/processed/ejemplos" / f"{nombre}.jpg")


def probar_modulo2():
    """Página del módulo 2: (1) con el repositorio actual; (2) con archivos falsos completos."""
    pagina = str(APP / "pages" / "2_Conduccion_distractiva.py")
    a = AppTest.from_file(pagina, default_timeout=120).run()
    assert not a.exception, a.exception
    estado = [i.value for i in a.info]
    from modulo2_conduccion.src import predict
    with tempfile.TemporaryDirectory() as tmp:
        crear_modulo2_falso(Path(tmp))
        predict.configurar(tmp)
        try:
            a = AppTest.from_file(pagina, default_timeout=120).run()
            assert not a.exception, a.exception
            assert a.error or a.success, "debe mostrar la decisión de alerta"
            a.slider[0].set_value(0.0).run()        # umbral 0 → siempre alerta
            assert a.error and not a.exception
            a.slider[0].set_value(1.0).run()        # umbral 1 → sin alerta
            assert a.success and not a.exception
            a.radio[0].set_value("Subir mi foto").run()
            assert not a.exception
            # Una foto subida se analiza, pero su resultado vive solo en la sesión (no en el caché compartido).
            foto = next((Path(tmp) / "data/processed/ejemplos").glob("*.jpg")).read_bytes()
            a.file_uploader[0].upload("mi_foto.jpg", foto, "image/jpeg").run()
            assert not a.exception and (a.error or a.success), "la foto subida debe analizarse"
            assert "m2_subida" in a.session_state, "el resultado de la foto subida debe quedar en la sesión"
            a.slider[0].set_value(0.0).run()        # mover el umbral no vuelve a analizar ni falla
            assert a.error and not a.exception
            a.radio[0].set_value("Usar una foto de ejemplo").run()
            assert "m2_subida" not in a.session_state, "al volver a los ejemplos se descarta la foto subida"
        finally:
            predict.configurar(predict.ROOT)
    return estado


def main():
    t0 = time.time()
    ini = AppTest.from_file(str(APP / "Inicio.py"), default_timeout=120).run()
    assert not ini.exception, ini.exception
    assert [t.label for t in ini.tabs][0] == "Todos"          # pestañas de destinos destacados
    ini.selectbox[0].set_value("Leh Ladakh").run()            # buscador «¿A dónde quieres ir?»
    assert not ini.exception, ini.exception
    for pagina in ("1_Demanda_y_operacion.py", "2_Conduccion_distractiva.py"):
        a = AppTest.from_file(str(APP / "pages" / pagina), default_timeout=60).run()
        assert not a.exception, (pagina, a.exception)
    a = AppTest.from_file(str(APP / "pages" / "3_Recomendacion_de_destinos.py"), default_timeout=120).run()
    assert not a.exception, a.exception
    a.number_input[0].set_value(234).run()          # otro cliente
    assert not a.exception
    a.multiselect[0].set_value(["Playa", "Naturaleza"]).run()   # combinación nueva → aviso
    assert any("no aparece en nuestros datos" in w.value for w in a.warning)
    a.button_group[0].set_value(5).run()            # K = 5 con los botones del cliente existente
    assert not a.exception
    a.button_group[1].set_value(1).run()            # K = 1 en el cliente nuevo
    assert not a.exception
    a.multiselect[0].set_value([]).run()            # sin preferencias → aviso
    assert any("al menos un tipo" in w.value for w in a.warning)
    estado2 = probar_modulo2()
    print("Módulo 2 con el repositorio actual:", estado2 or "listo")
    print(f"Todas las pruebas de la app pasaron ({time.time() - t0:.1f} s).")


if __name__ == "__main__":
    main()
