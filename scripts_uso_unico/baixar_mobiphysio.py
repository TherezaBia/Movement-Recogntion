#!/usr/bin/env python3
"""
Baixa uma pasta compartilhada do SharePoint/OneDrive ("qualquer pessoa com o link")
arquivo por arquivo, sem zip, retomando de onde parou se a conexão cair.

So usa a biblioteca padrao do Python 3.8+ (nao precisa instalar nada).

Uso basico:
    python baixar_mobiphysio.py --destino D:\\MobiPhysio

Outras opcoes:
    --listar            so lista arquivos e tamanhos (nao baixa nada)
    --verificar         confere se tudo que esta no SharePoint existe no disco com o tamanho certo
    --filtro E01        baixa so arquivos cujo caminho contem "E01" (pode repetir a opcao)
    --paralelo 3        quantos arquivos baixar ao mesmo tempo (padrao 2)
    --link URL          usar outro link de compartilhamento
"""

import argparse
import csv
import http.client
import http.cookiejar
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

LINK_PADRAO = ("https://ewubd-my.sharepoint.com/:f:/g/personal/tauhid_iqbal_ewubd_edu/"
               "IgDv-I-npqeGTq0gGDITZCBIAces-1DyWtt21pzjQsNPmDg?e=elJhFS")

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")
BLOCO = 1024 * 1024  # 1 MB
TENTATIVAS = 8


def fmt_tam(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:.1f} {u}" if u != "B" else f"{n} B"
        n /= 1024


class SharePoint:
    def __init__(self, link):
        self.link = link
        self.lock = threading.Lock()
        self._novo_opener()
        self.site = None      # ex.: https://ewubd-my.sharepoint.com/personal/tauhid_iqbal_ewubd_edu
        self.raiz = None      # ex.: /personal/tauhid_iqbal_ewubd_edu/Documents/MobiPhysio

    def _novo_opener(self):
        self.cj = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cj))
        self.opener.addheaders = [("User-Agent", UA)]

    def autenticar(self):
        """Abre o link de compartilhamento para receber o cookie de acesso (FedAuth)."""
        with self.lock:
            self._novo_opener()
            resp = self.opener.open(self.link, timeout=60)
            final = resp.geturl()
            resp.read()
            q = urllib.parse.parse_qs(urllib.parse.urlparse(final).query)
            caminho = (q.get("id") or q.get("RootFolder") or [None])[0]
            if not caminho:
                raise RuntimeError(
                    "Nao consegui descobrir a pasta a partir do link.\n"
                    f"O link redirecionou para: {final}\n"
                    "Talvez o link exija login ou tenha expirado. Teste abrir o link numa janela anonima do navegador.")
            caminho = urllib.parse.unquote(caminho)
            partes = [p for p in caminho.split("/") if p]
            u = urllib.parse.urlparse(final)
            # sites pessoais (OneDrive): /personal/<usuario>; sites de equipe: /sites/<nome>
            self.site = f"{u.scheme}://{u.netloc}/{partes[0]}/{partes[1]}"
            if self.raiz is None:
                self.raiz = "/" + "/".join(partes)

    def _req(self, url, headers=None):
        r = urllib.request.Request(url, headers=headers or {})
        return self.opener.open(r, timeout=120)

    @staticmethod
    def _esc(caminho):
        return urllib.parse.quote(caminho.replace("'", "''"), safe="/")

    def api_json(self, rel):
        url = f"{self.site}/_api/{rel}"
        for t in range(TENTATIVAS):
            try:
                with self._req(url, {"Accept": "application/json;odata=nometadata"}) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
                    self.autenticar()
                elif e.code not in (429, 500, 502, 503, 504):
                    raise
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError):
                pass
            time.sleep(min(60, 2 ** t))
        raise RuntimeError(f"Falha repetida ao acessar {url}")

    def listar(self, pasta=None, saida=None):
        """Lista recursivamente: retorna [(caminho_relativo, tamanho, caminho_servidor)]."""
        pasta = pasta or self.raiz
        saida = [] if saida is None else saida
        d = self.api_json(f"web/GetFolderByServerRelativePath(decodedurl='{self._esc(pasta)}')"
                          "?$expand=Files,Folders")
        for f in d.get("Files", []):
            srv = f["ServerRelativeUrl"]
            rel = srv[len(self.raiz):].lstrip("/")
            saida.append((rel, int(f["Length"]), srv))
        for sub in d.get("Folders", []):
            if sub.get("Name") == "Forms" and pasta.count("/") <= 3:
                continue  # pasta de sistema da biblioteca
            self.listar(sub["ServerRelativeUrl"], saida)
        return saida

    def url_arquivo(self, srv):
        return f"{self.site}/_api/web/GetFileByServerRelativePath(decodedurl='{self._esc(srv)}')/$value"


def baixar_um(sp, rel, tam, srv, destino, progresso):
    alvo = os.path.join(destino, *rel.split("/"))
    if os.path.exists(alvo) and os.path.getsize(alvo) == tam:
        progresso(tam, rel, "ja existe")
        return True
    os.makedirs(os.path.dirname(alvo), exist_ok=True)
    parcial = alvo + ".part"
    for t in range(TENTATIVAS):
        feito = os.path.getsize(parcial) if os.path.exists(parcial) else 0
        if feito > tam:
            os.remove(parcial)
            feito = 0
        if feito == tam:
            break
        headers = {"Range": f"bytes={feito}-"} if feito else {}
        try:
            with sp._req(sp.url_arquivo(srv), headers) as r:
                if feito and r.status != 206:   # servidor ignorou o Range: recomeça
                    feito = 0
                with open(parcial, "ab" if feito else "wb") as fh:
                    while True:
                        b = r.read(BLOCO)
                        if not b:
                            break
                        fh.write(b)
                        progresso(len(b), None, None)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                sp.autenticar()
            elif e.code == 416:
                os.remove(parcial)
            elif e.code not in (429, 500, 502, 503, 504):
                print(f"\n[ERRO] {rel}: HTTP {e.code}")
                return False
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError) as e:
            print(f"\n[aviso] {rel}: conexao caiu ({e}); tentando de novo...")
        if os.path.exists(parcial) and os.path.getsize(parcial) == tam:
            break
        time.sleep(min(60, 2 ** t))
    if os.path.exists(parcial) and os.path.getsize(parcial) == tam:
        os.replace(parcial, alvo)
        progresso(0, rel, "ok")
        return True
    print(f"\n[ERRO] {rel}: nao completou depois de {TENTATIVAS} tentativas (rode o script de novo)")
    return False


def main():
    ap = argparse.ArgumentParser(description="Baixa o dataset MobiPhysio do SharePoint, arquivo por arquivo.")
    ap.add_argument("--destino", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dados", "videos"),
                    help="pasta onde salvar (padrao: dados/videos)")
    ap.add_argument("--link", default=LINK_PADRAO)
    ap.add_argument("--listar", action="store_true", help="so listar, sem baixar")
    ap.add_argument("--verificar", action="store_true", help="conferir arquivos baixados")
    ap.add_argument("--filtro", action="append", help="baixar so caminhos que contem este texto")
    ap.add_argument("--paralelo", type=int, default=2)
    a = ap.parse_args()

    sp = SharePoint(a.link)
    print("Abrindo o link de compartilhamento...")
    sp.autenticar()
    print(f"Pasta: {sp.raiz}\nListando arquivos (pode levar alguns minutos)...")
    itens = sp.listar()
    if a.filtro:
        itens = [i for i in itens if any(f.lower() in i[0].lower() for f in a.filtro)]
    total = sum(i[1] for i in itens)
    print(f"{len(itens)} arquivos, {fmt_tam(total)} no total.")

    os.makedirs(a.destino, exist_ok=True)
    manifesto = os.path.join(a.destino, "_manifesto_sharepoint.csv")
    with open(manifesto, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["arquivo", "tamanho_bytes"])
        for rel, tam, _ in itens:
            w.writerow([rel, tam])

    if a.listar:
        for rel, tam, _ in itens:
            print(f"{tam:>15,}  {rel}")
        print(f"\nLista salva em {manifesto}")
        return

    if a.verificar:
        faltando, errados = [], []
        for rel, tam, _ in itens:
            p = os.path.join(a.destino, *rel.split("/"))
            if not os.path.exists(p):
                faltando.append(rel)
            elif os.path.getsize(p) != tam:
                errados.append((rel, os.path.getsize(p), tam))
        ok = len(itens) - len(faltando) - len(errados)
        print(f"\nOK: {ok} de {len(itens)} arquivos com o tamanho exato do SharePoint.")
        for r in faltando:
            print(f"  FALTANDO: {r}")
        for r, t1, t2 in errados:
            print(f"  TAMANHO ERRADO: {r} ({t1} no disco, {t2} no SharePoint)")
        if faltando or errados:
            print("\nRode o script sem --verificar para baixar o que falta.")
            sys.exit(1)
        print("Tudo completo.")
        return

    lock = threading.Lock()
    estado = {"bytes": 0, "arquivos": 0, "t0": time.time()}

    def progresso(n, rel, status):
        with lock:
            estado["bytes"] += n
            if rel:
                estado["arquivos"] += 1
            dt = max(1e-6, time.time() - estado["t0"])
            pct = 100 * estado["bytes"] / total if total else 100
            sys.stdout.write(f"\r{estado['arquivos']}/{len(itens)} arquivos  "
                             f"{fmt_tam(estado['bytes'])} de {fmt_tam(total)} ({pct:.1f}%)  "
                             f"{fmt_tam(estado['bytes'] / dt)}/s      ")
            sys.stdout.flush()

    falhas = []
    with ThreadPoolExecutor(max_workers=max(1, a.paralelo)) as ex:
        futs = {ex.submit(baixar_um, sp, rel, tam, srv, a.destino, progresso): rel
                for rel, tam, srv in itens}
        for f in as_completed(futs):
            try:
                if not f.result():
                    falhas.append(futs[f])
            except Exception as e:  # noqa
                print(f"\n[ERRO] {futs[f]}: {e}")
                falhas.append(futs[f])

    print()
    if falhas:
        print(f"\n{len(falhas)} arquivo(s) nao completaram. Rode o mesmo comando de novo: "
              "o script continua de onde parou.")
        sys.exit(1)
    print("\nDownload concluido. Para conferir, rode de novo com --verificar.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrompido. Rode o mesmo comando de novo para continuar de onde parou.")
        sys.exit(130)
