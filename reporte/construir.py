"""Construye el reporte técnico (entrada de blog) y verifica las reglas del enunciado.

Uso, desde la raíz del repositorio:
    python reporte/construir.py                 # verifica y genera reporte/blog/index.html
    python reporte/construir.py --solo-verificar
    python reporte/construir.py --verificar-enlaces   # además consulta cada DOI en Crossref y cada URL

Reglas que se verifican (enunciado, «Reporte técnico»):
  * Figuras y tablas numeradas, con título y fuente (Nota), y todas citadas en el texto.
  * Bibliografía APA 7: toda cita existe en referencias.yaml; cada referencia tiene DOI, URL o ISBN.
  * Con --verificar-enlaces: el DOI existe y su título y año coinciden; la URL responde.

Cómo escribir (detalle en reporte/README.md):
  Figura:  ![Título de la figura](figuras/archivo.png){#fig-nombre}
           (línea en blanco)
           Nota. Fuente o explicación, con citas si aplica [@clave].
  Tabla:   Tabla: Título de la tabla {#tbl-nombre}
           (línea en blanco, la tabla en Markdown, línea en blanco)
           Nota. Fuente.
  Mención en el texto: @fig-nombre o @tbl-nombre  ->  «Figura 3», «Tabla 2» (con enlace).
  Cita:    [@clave] -> (Autor, año);  @clave -> Autor (año).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

REPORTE = Path(__file__).resolve().parent
RAIZ = REPORTE.parent
SECCIONES = REPORTE / "secciones"
REFERENCIAS = REPORTE / "referencias.yaml"
ESTILO_CSL = REPORTE / "estilos" / "apa-es.csl"
PLANTILLA = REPORTE / "estilos" / "plantilla.html"
CSS = REPORTE / "estilos" / "blog.css"
SALIDA = REPORTE / "blog" / "index.html"

RE_FIGURA = re.compile(r"^!\[(?P<titulo>[^\]]+)\]\((?P<ruta>[^)\s]+)\)\{#(?P<id>fig-[\w-]+)\}\s*$")
RE_TABLA = re.compile(r"^Tabla:\s*(?P<titulo>.+?)\s*\{#(?P<id>tbl-[\w-]+)\}\s*$")
RE_TITULO = re.compile(r"^(?P<nivel>#{1,6})\s+(?P<texto>.*?)\s*(?:\{(?P<attrs>[^}]*)\})?\s*$")
RE_MENCION = re.compile(r"(?<![\w@])(?P<solo_numero>-?)@(?P<id>(?:fig|tbl|sec)-[\w-]*\w)")
RE_CITA = re.compile(r"(?<![\w@.])-?@(?P<clave>[A-Za-z][\w:.#$%&+?<>~/-]*\w)")
RE_NUMERO_A_MANO = re.compile(r"\b(Figura|Tabla|Figuras|Tablas|[Ss]ecci[oó]n|[Ss]ecciones)\s+\d+(\.\d+)*")
NOMBRES = {"fig": "Figura", "tbl": "Tabla", "sec": "sección"}


class Informe:
    def __init__(self):
        self.errores: list[str] = []
        self.avisos: list[str] = []

    def error(self, donde, msg):
        self.errores.append(f"{donde}: {msg}")

    def aviso(self, donde, msg):
        self.avisos.append(f"{donde}: {msg}")


def sin_codigo(texto):
    """Quita bloques y fragmentos de código para no confundir `@algo` del código con citas."""
    texto = re.sub(r"```.*?```", lambda m: "\n" * m.group(0).count("\n"), texto, flags=re.S)
    return re.sub(r"`[^`\n]*`", "", texto)


def leer_secciones():
    archivos = sorted(SECCIONES.glob("*.md"))
    if not archivos:
        sys.exit(f"No hay secciones en {SECCIONES}")
    return [(a, a.read_text(encoding="utf-8")) for a in archivos]


def numerar(secciones, inf: Informe):
    """Primera pasada: numera figuras y tablas en orden de aparición, y calcula el número que Pandoc
    pondrá a cada sección (--number-sections) para las que tienen etiqueta {#sec-...}."""
    numeros, origen = {}, {}
    cuenta = {"fig": 0, "tbl": 0}
    niveles = [0] * 6
    for archivo, texto in secciones:
        for n, linea in enumerate(sin_codigo(texto).splitlines(), 1):
            mt = RE_TITULO.match(linea)
            if mt:
                attrs = (mt.group("attrs") or "").split()
                if ".unnumbered" in attrs or "-" in attrs:
                    continue
                k = len(mt.group("nivel")) - 1
                niveles[k] += 1
                niveles[k + 1:] = [0] * (5 - k)
                ident = next((a[1:] for a in attrs if a.startswith("#sec-")), None)
                if ident:
                    if ident in numeros:
                        inf.error(f"{archivo.name}:{n}", f"la etiqueta {ident} ya se usó en {origen[ident]}")
                    numeros[ident] = ".".join(str(x) for x in niveles[:k + 1])
                    origen[ident] = f"{archivo.name}:{n}"
                continue
        for n, linea in enumerate(texto.splitlines(), 1):
            m = RE_FIGURA.match(linea) or RE_TABLA.match(linea)
            if not m:
                if linea.startswith("![") and "{#fig-" not in linea:
                    inf.aviso(f"{archivo.name}:{n}", "imagen sin etiqueta {#fig-...}: no se numera ni se verifica")
                continue
            ident = m.group("id")
            tipo = ident[:3]
            if ident in numeros:
                inf.error(f"{archivo.name}:{n}", f"la etiqueta {ident} ya se usó en {origen[ident]}")
                continue
            cuenta[tipo] += 1
            numeros[ident] = cuenta[tipo]
            origen[ident] = f"{archivo.name}:{n}"
    return numeros, origen


def transformar(archivo, texto, numeros, inf: Informe):
    """Segunda pasada: convierte figuras y tablas al formato APA y reemplaza las menciones."""
    lineas = texto.splitlines()
    salida, i = [], 0

    def nota_siguiente(j):
        """Índice del párrafo 'Nota.' que sigue a la línea j (saltando líneas en blanco), o None."""
        while j < len(lineas) and not lineas[j].strip():
            j += 1
        return j if j < len(lineas) and lineas[j].startswith("Nota.") else None

    def tomar_parrafo(j):
        parrafo = []
        while j < len(lineas) and lineas[j].strip():
            parrafo.append(lineas[j])
            j += 1
        return " ".join(parrafo), j

    while i < len(lineas):
        linea = lineas[i]
        mf, mt = RE_FIGURA.match(linea), RE_TABLA.match(linea)
        if mf:
            ident, titulo, ruta = mf.group("id"), mf.group("titulo"), mf.group("ruta")
            if not ((REPORTE / ruta).exists() or (RAIZ / ruta).exists()):
                inf.error(f"{archivo.name}:{i + 1}", f"no existe la imagen {ruta}")
            j = nota_siguiente(i + 1)
            nota = ""
            if j is None:
                inf.error(f"{archivo.name}:{i + 1}", f"la {ident} no tiene párrafo «Nota.» con su fuente")
                i += 1
            else:
                nota, i = tomar_parrafo(j)
                nota = nota[len("Nota."):].strip()
            salida += [f"::: {{#{ident} .figura}}", f"**Figura {numeros[ident]}**", "",
                       f"*{titulo}*", "", f"![{titulo}]({ruta})", ""]
            if nota:
                salida += [f"*Nota.* {nota}", ""]
            salida += [":::", ""]
            continue
        if mt:
            ident, titulo = mt.group("id"), mt.group("titulo")
            j = i + 1
            while j < len(lineas) and not lineas[j].strip():
                j += 1
            tabla, k = tomar_parrafo_crudo(lineas, j)
            if not tabla or not tabla[0].lstrip().startswith("|"):
                inf.error(f"{archivo.name}:{i + 1}", f"después de «Tabla:» debe venir la tabla ({ident})")
            jn = nota_siguiente(k)
            nota = ""
            if jn is None:
                inf.error(f"{archivo.name}:{i + 1}", f"la {ident} no tiene párrafo «Nota.» con su fuente")
                i = k
            else:
                nota, i = tomar_parrafo(jn)
                nota = nota[len("Nota."):].strip()
            salida += [f"::: {{#{ident} .tabla}}", f"**Tabla {numeros[ident]}**", "", f"*{titulo}*", ""]
            salida += tabla + [""]
            if nota:
                salida += [f"*Nota.* {nota}", ""]
            salida += [":::", ""]
            continue
        salida.append(linea)
        i += 1

    texto = "\n".join(salida) + "\n"

    def reemplazar(m):
        ident = m.group("id")
        if ident not in numeros:
            inf.error(archivo.name, f"se menciona @{ident} pero esa figura, tabla o sección no existe")
            return m.group(0)
        if m.group("solo_numero"):  # -@tbl-x -> «16», para escribir «Tablas 16 y 19»
            return f"[{numeros[ident]}](#{ident})"
        return f"[{NOMBRES[ident[:3]]} {numeros[ident]}](#{ident})"

    return RE_MENCION.sub(reemplazar, texto)


def tomar_parrafo_crudo(lineas, j):
    bloque = []
    while j < len(lineas) and lineas[j].strip():
        bloque.append(lineas[j])
        j += 1
    return bloque, j


def verificar_menciones(secciones, numeros, origen, inf: Informe):
    todo = "\n".join(sin_codigo(t) for _, t in secciones)
    mencionadas = {m.group("id") for m in RE_MENCION.finditer(todo)}
    for ident in numeros:
        if ident.startswith("sec-"):
            continue
        if ident not in mencionadas:
            tipo = "figura" if ident.startswith("fig") else "tabla"
            inf.error(origen[ident], f"la {tipo} {ident} nunca se menciona en el texto (huérfana)")
    for archivo, texto in secciones:
        for n, linea in enumerate(sin_codigo(texto).splitlines(), 1):
            if RE_FIGURA.match(linea) or RE_TABLA.match(linea):
                continue
            for m in RE_NUMERO_A_MANO.finditer(linea):
                inf.aviso(f"{archivo.name}:{n}", f"«{m.group(0)}» escrito a mano; usa @fig-..., @tbl-... "
                          "o @sec-... para que el número se actualice solo")


def cargar_referencias(inf: Informe):
    datos = yaml.safe_load(REFERENCIAS.read_text(encoding="utf-8")) or {}
    refs = {r["id"]: r for r in datos.get("references", [])}
    for clave, r in refs.items():
        if not (r.get("DOI") or r.get("URL") or r.get("ISBN")):
            inf.error("referencias.yaml", f"«{clave}» no tiene DOI, URL ni ISBN: no se puede verificar")
        if r.get("DOI", "").startswith("http"):
            inf.error("referencias.yaml", f"«{clave}»: el DOI va sin https://doi.org/ (solo 10.xxxx/...)")
        if not r.get("issued"):
            inf.error("referencias.yaml", f"«{clave}» no tiene fecha (issued)")
    return refs


def verificar_citas(secciones, refs, inf: Informe):
    citadas = set()
    for archivo, texto in secciones:
        limpio = RE_MENCION.sub("", sin_codigo(texto))
        limpio = re.sub(r"\S+@\S+\.\w+", "", limpio)  # correos
        for n, linea in enumerate(limpio.splitlines(), 1):
            for m in RE_CITA.finditer(linea):
                clave = m.group("clave")
                citadas.add(clave)
                if clave not in refs:
                    inf.error(f"{archivo.name}:{n}", f"se cita @{clave} pero no está en referencias.yaml")
    for clave in refs:
        if clave not in citadas:
            inf.aviso("referencias.yaml", f"«{clave}» no se cita en el texto: no aparecerá en la lista")
    return citadas


def normalizar(t):
    t = unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def consultar_doi(doi, cabeceras):
    """Título y año de un DOI según Crossref (artículos) o, si no lo tiene, DataCite (conjuntos de datos)."""
    try:
        url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
        with urllib.request.urlopen(urllib.request.Request(url, headers=cabeceras), timeout=20) as resp:
            msg = json.load(resp)["message"]
        anio = None
        for campo in ("published-print", "published-online", "issued"):
            if msg.get(campo, {}).get("date-parts", [[None]])[0][0]:
                anio = msg[campo]["date-parts"][0][0]
                break
        return (msg.get("title") or [""])[0], anio, "Crossref"
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    url = "https://api.datacite.org/dois/" + urllib.parse.quote(doi)
    with urllib.request.urlopen(urllib.request.Request(url, headers=cabeceras), timeout=20) as resp:
        attr = json.load(resp)["data"]["attributes"]
    return (attr.get("titles") or [{}])[0].get("title", ""), attr.get("publicationYear"), "DataCite"


def verificar_enlaces(refs, citadas, inf: Informe):
    """Consulta Crossref (o DataCite) por cada DOI (título y año) y prueba cada URL. Solo envía el DOI o la URL."""
    cabeceras = {"User-Agent": "reporte-trabajo3/1.0 (verificacion de referencias)"}
    for clave in sorted(citadas & set(refs)):
        r = refs[clave]
        if r.get("DOI"):
            try:
                titulo_cr, anio_cr, fuente = consultar_doi(r["DOI"], cabeceras)
                anio = r["issued"]["date-parts"][0][0]
                t1, t2 = normalizar(r.get("title", "")), normalizar(titulo_cr)
                if not (t1 and t2 and (t1.startswith(t2[:40]) or t2.startswith(t1[:40]))):
                    inf.error(f"DOI {clave}", f"el título no coincide con {fuente}: «{titulo_cr}»")
                if anio_cr and abs(int(anio) - int(anio_cr)) > 1:
                    inf.error(f"DOI {clave}", f"año {anio} distinto del de {fuente} ({anio_cr})")
                elif anio_cr and int(anio) != int(anio_cr):
                    inf.aviso(f"DOI {clave}", f"año {anio}; {fuente} dice {anio_cr} (impreso vs. en línea)")
                print(f"  ✓ DOI {clave}" + ("" if fuente == "Crossref" else f" ({fuente})"))
            except Exception as e:  # DOI inexistente (404) o red caída
                inf.error(f"DOI {clave}", f"no se pudo verificar {r['DOI']} en Crossref ni en DataCite: {e}")
        elif r.get("URL"):
            try:
                req = urllib.request.Request(r["URL"], headers=cabeceras)
                with urllib.request.urlopen(req, timeout=20) as resp:
                    estado = resp.status
                print(f"  ✓ URL {clave} ({estado})")
            except Exception as e:
                inf.aviso(f"URL {clave}", f"{r['URL']} no respondió ({e}); revísala a mano en el navegador")


def construir_html(texto, inf: Informe):
    import pypandoc

    pandoc = pypandoc.get_pandoc_path()
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        pandoc, "-f", "markdown-implicit_figures", "-t", "html5", "--standalone", "--embed-resources",
        "--citeproc", f"--bibliography={REFERENCIAS}", f"--csl={ESTILO_CSL}",
        "-M", "lang=es-ES", "-M", "link-citations=true", "-M", "toc-title=Contenido",
        "--toc", "--toc-depth=2", "--number-sections", "--mathml", f"--css={CSS}", f"--template={PLANTILLA}",
        f"--resource-path={REPORTE}:{RAIZ}", "-o", str(SALIDA),
    ]
    proc = subprocess.run(cmd, input=texto, capture_output=True, text=True, cwd=REPORTE)
    for linea in proc.stderr.splitlines():
        if "citation" in linea.lower() and "not found" in linea.lower():
            inf.error("pandoc", linea.strip())
        elif linea.strip():
            inf.aviso("pandoc", linea.strip())
    if proc.returncode != 0:
        inf.error("pandoc", f"falló con código {proc.returncode}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solo-verificar", action="store_true", help="no genera el HTML")
    ap.add_argument("--verificar-enlaces", action="store_true", help="consulta DOI en Crossref y prueba URL")
    args = ap.parse_args()

    inf = Informe()
    secciones = leer_secciones()
    numeros, origen = numerar(secciones, inf)
    verificar_menciones(secciones, numeros, origen, inf)
    refs = cargar_referencias(inf)
    citadas = verificar_citas(secciones, refs, inf)
    if args.verificar_enlaces:
        print("Verificando DOI y URL…")
        verificar_enlaces(refs, citadas, inf)
    texto = "\n\n".join(transformar(a, t, numeros, inf) for a, t in secciones)
    if not args.solo_verificar and not inf.errores:
        construir_html(texto, inf)

    n_fig = sum(1 for k in numeros if k.startswith("fig"))
    n_tbl = sum(1 for k in numeros if k.startswith("tbl"))
    print(f"\n{len(secciones)} secciones · {n_fig} figuras · {n_tbl} tablas · "
          f"{len(citadas & set(refs))} referencias citadas de {len(refs)}")
    for a in inf.avisos:
        print(f"  ⚠ {a}")
    for e in inf.errores:
        print(f"  ✗ {e}")
    if inf.errores:
        print(f"\n{len(inf.errores)} error(es): corrígelos antes de publicar. No se generó el blog.")
        sys.exit(1)
    if not args.solo_verificar:
        print(f"\n✓ Blog generado: {SALIDA.relative_to(RAIZ)} ({SALIDA.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
