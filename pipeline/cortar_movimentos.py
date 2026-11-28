"""Corta 1 movimento completo de abdução (E01) por vídeo, com margem antes e depois.

Saídas (em pasta_saida):
  clipes/<video_id>.mp4     clipe cortado (rotação corrigida)
  graficos/<video_id>.png   sinal de maior variância + corte com margem
  resumo_cortes.csv         tabela com frames e tempos de corte (salva a cada vídeo)

Uso:
  python pipeline/cortar_movimentos.py --videos "C:\\pasta\\E01" --saida "C:\\pasta\\cortes"
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from urllib.request import urlretrieve

import av
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, medfilt, savgol_filter

import caminhos
from extrair_landmarks_mobi import EXTENSOES_VIDEO, NOMES_PONTOS, URL_MODELO, quadro_exibicao

EIXOS = ["world_x", "world_y", "world_z"]
# Exclui rosto (0..10) e dedos das mãos (17..22: pinky, index, thumb) — vai até os punhos
INDICES_CORPO = [i for i in range(11, 33) if i not in range(17, 23)]
PONTOS_CORPO = [NOMES_PONTOS[i] for i in INDICES_CORPO]
PADRAO_E01 = re.compile(r"E01_P\d+_[A-Za-z]+_[A-Za-z]+_[A-Za-z]+", re.IGNORECASE)

# Parâmetros do corte (E01 - Abdução)
VISIBILIDADE_MIN = 0.50
JANELA_MEDIANA_S = 0.20   # remove saltos/ruídos do MediaPipe
JANELA_SUAV_S = 0.25      # suavização Savitzky-Golay
FRAC_PROEMINENCIA = 0.30  # altura mínima de pico/vale (30% da amplitude)
DIST_MIN_S = 0.30         # distância mínima entre picos (s)
FRAC_BORDA = 0.25         # início/fim do vídeo contam como repouso até 25% da amplitude
FRAC_LIMIAR = 0.10        # início/fim do movimento a 10% acima do repouso
MARGEM_S_PADRAO = 0.30    # margem extra antes e depois do movimento (s)


def preparar_detector(pasta_modelo: Path):
    import mediapipe as mp

    pasta_modelo.mkdir(parents=True, exist_ok=True)
    modelo = pasta_modelo / "pose_landmarker_full.task"
    if not modelo.is_file():
        tmp = modelo.with_suffix(".download")
        try:
            urlretrieve(URL_MODELO, tmp)
            tmp.replace(modelo)
        finally:
            tmp.unlink(missing_ok=True)
    return mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(modelo)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
    )


def extrair_coordenadas(caminho_video: Path, opcoes_mp):
    """Lê o vídeo com MediaPipe em memória (sem salvar CSV de landmarks)."""
    import mediapipe as mp

    tempos, detectados, linhas = [], [], []
    ultimo_t, primeiro_pts = -1, None
    with av.open(str(caminho_video)) as fonte, \
            mp.tasks.vision.PoseLandmarker.create_from_options(opcoes_mp) as detector:
        stream = fonte.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 30.0
        for idx, quadro in enumerate(fonte.decode(stream)):
            pts = quadro.time
            if primeiro_pts is None and pts is not None:
                primeiro_pts = pts - (idx / fps if fps > 0 else 0)
            t = round((pts - primeiro_pts) * 1000) if pts is not None else None
            if t is None or t <= ultimo_t:
                t = max(round(idx * 1000 / fps), ultimo_t + 1)
            ultimo_t = t

            pixels, _ = quadro_exibicao(quadro)
            res = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels), t)
            tem_pose = bool(res.pose_landmarks and res.pose_world_landmarks)
            tempos.append(t)
            detectados.append(int(tem_pose))
            if tem_pose:
                a, b = res.pose_landmarks[0], res.pose_world_landmarks[0]
                linhas.append([
                    v for k in INDICES_CORPO
                    for v in (b[k].x, b[k].y, b[k].z, a[k].visibility)
                ])
            else:
                linhas.append([np.nan] * (len(PONTOS_CORPO) * 4))

    cols = [f"{p}_{c}" for p in PONTOS_CORPO for c in (*EIXOS, "visibility")]
    df = pd.DataFrame(linhas, columns=cols)
    return np.array(tempos, float), np.array(detectados, int), df


def suavizar(sinal: np.ndarray, fps: float) -> np.ndarray:
    k = int(round(JANELA_MEDIANA_S * fps)) | 1
    if 3 <= k < len(sinal):
        sinal = medfilt(sinal, k)
    jan = int(round(JANELA_SUAV_S * fps)) | 1
    jan = min(jan, len(sinal) - (1 - len(sinal) % 2))
    return savgol_filter(sinal, jan, polyorder=2) if jan >= 5 else sinal.copy()


def escolher_maior_variancia(df: pd.DataFrame, fps: float):
    """Escolhe a coordenada do corpo (visibilidade >= 0.5) com maior variância."""
    candidatos = [
        f"{p}_{e}" for p in PONTOS_CORPO
        if df[f"{p}_visibility"].mean() >= VISIBILIDADE_MIN
        for e in EIXOS
    ]
    if not candidatos:
        raise ValueError("Nenhum ponto com visibilidade suficiente")
    suaves, variancias = {}, {}
    for c in candidatos:
        bruto = df[c].interpolate(limit_direction="both").to_numpy(float)
        suaves[c] = suavizar(bruto, fps)
        variancias[c] = float(np.var(suaves[c]))
    melhor = max(variancias, key=variancias.get)
    bruto = df[melhor].interpolate(limit_direction="both").to_numpy(float)
    return melhor, bruto, suaves[melhor]


def encontrar_movimento_e01(suave: np.ndarray, fps: float, margem_s: float):
    """Encontra o ciclo de maior amplitude na abdução (repouso = braço abaixado).

    No MediaPipe, world_y aponta para baixo: braço abaixado = valor alto, braço levantado = valor baixo.
    Por isso invertemos o sinal internamente (o = -suave) para que repouso seja vale e elevação seja pico.
    """
    n = len(suave)
    amp_total = float(np.ptp(suave))
    if amp_total == 0:
        raise ValueError("Sinal constante")
    o = -suave

    prom = FRAC_PROEMINENCIA * amp_total
    dist = max(1, int(DIST_MIN_S * fps))
    picos, _ = find_peaks(o, prominence=prom, distance=dist)
    vales = list(find_peaks(-o, prominence=prom, distance=dist)[0])
    lim_borda = o.min() + FRAC_BORDA * amp_total
    if o[0] <= lim_borda and (not vales or vales[0] != 0):
        vales.insert(0, 0)
    if o[-1] <= lim_borda and vales[-1:] != [n - 1]:
        vales.append(n - 1)
    vales = np.array(sorted(set(vales)), dtype=int)

    ciclos = []
    for a, b in zip(vales[:-1], vales[1:]):
        dentro = picos[(picos > a) & (picos < b)]
        if len(dentro):
            p = int(dentro[np.argmax(o[dentro])])
            ciclos.append((int(a), p, int(b), float(o[p] - max(o[a], o[b]))))
    if not ciclos:
        return dict(picos=picos, vales=vales, n_ciclos=0, corte=None)

    a, p, b, amplitude = max(ciclos, key=lambda c: c[3])
    # Refina início/fim a 10% acima do repouso e aplica a margem
    lim_ini = o[a] + FRAC_LIMIAR * (o[p] - o[a])
    lim_fim = o[b] + FRAC_LIMIAR * (o[p] - o[b])
    ini_base = next((i for i in range(p, a - 1, -1) if o[i] <= lim_ini), a)
    fim_base = next((i for i in range(p, b + 1) if o[i] <= lim_fim), b)
    margem_f = int(round(margem_s * fps))
    ini = max(0, ini_base - margem_f)
    fim = min(n - 1, fim_base + margem_f)
    return dict(
        picos=picos, vales=vales, n_ciclos=len(ciclos),
        corte=(ini_base, fim_base, ini, p, fim, amplitude),
    )


def salvar_clipe(caminho_video: Path, destino: Path, frame_ini: int, frame_fim: int):
    """Recorta o vídeo de frame_ini até frame_fim com escrita atômica e rotação corrigida."""
    temporario = destino.with_suffix(".tmp.mp4")
    try:
        with av.open(str(caminho_video)) as fonte:
            stream_in = fonte.streams.video[0]
            fps = float(stream_in.average_rate) if stream_in.average_rate else 30.0
            saida = stream_out = None
            try:
                for idx, quadro in enumerate(fonte.decode(stream_in)):
                    if idx > frame_fim:
                        break
                    if idx < frame_ini:
                        continue
                    pixels, _ = quadro_exibicao(quadro)
                    if saida is None:
                        h, w = pixels.shape[:2]
                        saida = av.open(str(temporario), mode="w")
                        stream_out = saida.add_stream("libx264", rate=round(fps))
                        stream_out.width = max(2, w // 2 * 2)
                        stream_out.height = max(2, h // 2 * 2)
                        stream_out.pix_fmt = "yuv420p"
                    vf = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                    vf = vf.reformat(width=stream_out.width, height=stream_out.height, format="yuv420p")
                    for pkt in stream_out.encode(vf):
                        saida.mux(pkt)
                if stream_out is not None:
                    for pkt in stream_out.encode():
                        saida.mux(pkt)
            finally:
                if saida is not None:
                    saida.close()
        os.replace(temporario, destino)
    finally:
        temporario.unlink(missing_ok=True)


def salvar_grafico(destino: Path, vid: str, tempos, bruto, suave, det, nome_sinal: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = (tempos - tempos[0]) / 1000
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(t, bruto, color="0.75", lw=1, label="bruto")
    ax.plot(t, suave, color="C0", lw=1.6, label="suavizado")
    ax.plot(t[det["picos"]], suave[det["picos"]], "^", color="C3", label="extremo do movimento")
    ax.plot(t[det["vales"]], suave[det["vales"]], "v", color="C2", label="repouso")
    if det["corte"] is not None:
        ini_base, fim_base, ini, _, fim, _ = det["corte"]
        ax.axvspan(t[ini], t[fim], color="C1", alpha=0.25, label="clipe cortado (com margem)")
        ax.axvline(t[ini_base], color="C1", ls="--", lw=1, alpha=0.8, label="início/fim sem margem")
        ax.axvline(t[fim_base], color="C1", ls="--", lw=1, alpha=0.8)
    ax.margins(y=0.18)
    ax.invert_yaxis()  # repouso embaixo, braço levantado em cima
    ax.set(title=f"{vid} — sinal: {nome_sinal}", xlabel="tempo (s)", ylabel=nome_sinal)
    ax.legend(loc="upper right", fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(destino, dpi=110)
    plt.close(fig)


def executar_cortes(pasta_videos=None, pasta_saida=None, margem_s=MARGEM_S_PADRAO,
                    graficos=True, forcar=False):
    """Corta sequencialmente todos os vídeos E01 de pasta_videos (retoma de onde parou)."""
    pasta_videos = Path(pasta_videos or caminhos.VIDEOS)
    pasta_saida = Path(pasta_saida or caminhos.CORTES)
    pasta_clipes = pasta_saida / "clipes"
    pasta_graficos = pasta_saida / "graficos"
    pasta_clipes.mkdir(parents=True, exist_ok=True)
    if graficos:
        pasta_graficos.mkdir(parents=True, exist_ok=True)

    videos = {}
    for p in sorted(pasta_videos.rglob("*")):
        if not (p.is_file() and p.suffix.lower() in EXTENSOES_VIDEO):
            continue
        if not PADRAO_E01.fullmatch(p.stem):
            print(f"[ignorado] fora do padrão E01 (ou cópia): {p.name}")
            continue
        videos[p.stem] = p
    if not videos:
        raise FileNotFoundError(f"Nenhum vídeo E01 encontrado em {pasta_videos}")

    arquivo_resumo = pasta_saida / "resumo_cortes.csv"
    anteriores = {}
    if not forcar and arquivo_resumo.is_file():
        df_ant = pd.read_csv(arquivo_resumo, dtype={"video_id": str})
        anteriores = {r["video_id"]: r.to_dict() for _, r in df_ant.iterrows()}

    def ja_pronto(vid):
        return (
            not forcar
            and (pasta_clipes / f"{vid}.mp4").is_file()
            and (not graficos or (pasta_graficos / f"{vid}.png").is_file())
        )

    pendentes = [vid for vid in videos if not ja_pronto(vid)]
    opcoes_mp = preparar_detector(caminhos.MODELOS) if pendentes else None

    total = len(videos)
    resumos = {}
    for i, (vid, caminho_video) in enumerate(videos.items(), 1):
        if vid not in pendentes:
            resumos[vid] = anteriores.get(vid, {"video_id": vid, "status": "reutilizado"})
            print(f"[{i}/{total}] {vid}: já cortado (pulado)")
            continue
        try:
            tempos, detectados, df = extrair_coordenadas(caminho_video, opcoes_mp)
            dur_s = (tempos[-1] - tempos[0]) / 1000
            fps = (len(tempos) - 1) / dur_s if dur_s > 0 else 30.0
            if detectados.mean() < 0.5:
                raise ValueError("Menos de 50% dos frames com pose detectada")
            nome_sinal, bruto, suave = escolher_maior_variancia(df, fps)
            det = encontrar_movimento_e01(suave, fps, margem_s)
            if graficos:
                salvar_grafico(pasta_graficos / f"{vid}.png", vid, tempos, bruto, suave, det, nome_sinal)
            if det["corte"] is None:
                info = {"video_id": vid, "status": "sem_ciclo_completo", "sinal": nome_sinal}
            else:
                ini_base, fim_base, ini, p, fim, amp = det["corte"]
                salvar_clipe(caminho_video, pasta_clipes / f"{vid}.mp4", ini, fim)
                info = {
                    "video_id": vid, "status": "ok", "sinal": nome_sinal,
                    "n_ciclos": det["n_ciclos"], "frames_video": len(tempos),
                    "frame_inicio_sem_margem": ini_base, "frame_fim_sem_margem": fim_base,
                    "frame_inicio": ini, "frame_pico": p, "frame_fim": fim,
                    "t_inicio_ms": int(tempos[ini]), "t_fim_ms": int(tempos[fim]),
                    "duracao_ms": int(tempos[fim] - tempos[ini]),
                    "margem_s": margem_s, "amplitude": round(amp, 5),
                }
        except Exception as e:
            info = {"video_id": vid, "status": "erro", "erro": str(e)}

        resumos[vid] = info
        extra = (
            f"frames {info['frame_inicio']}-{info['frame_fim']} ({info['duracao_ms']} ms)"
            if info["status"] == "ok" else info.get("erro", "")
        )
        print(f"[{i}/{total}] {vid}: {info['status']} {extra}")
        pd.DataFrame(resumos.values()).to_csv(arquivo_resumo, index=False)

    resumo = pd.DataFrame(resumos.values())
    resumo.to_csv(arquivo_resumo, index=False)
    ok = resumo["status"].isin(["ok", "reutilizado"]).sum()
    print(f"\n{ok}/{len(resumo)} clipes prontos em {pasta_saida}")
    return resumo


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Corta 1 movimento completo de abdução (E01) por vídeo.")
    ap.add_argument("--videos", help="pasta com os vídeos E01 (padrão: dados/videos)")
    ap.add_argument("--saida", help="pasta de saída (padrão: dados/saida/cortes)")
    ap.add_argument("--margem-s", type=float, default=MARGEM_S_PADRAO, dest="margem_s",
                    help="margem antes e depois em segundos (padrão: 0.30)")
    ap.add_argument("--sem-graficos", action="store_true")
    ap.add_argument("--forcar", action="store_true", help="recorta mesmo se o clipe já existir")
    a = ap.parse_args()
    executar_cortes(a.videos, a.saida, a.margem_s, not a.sem_graficos, a.forcar)
