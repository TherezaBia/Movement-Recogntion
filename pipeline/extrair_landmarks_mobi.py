"""Extração reutilizável de 33 landmarks do MediaPipe Pose para vídeos MobiPhysio.

Baseado no notebook de extração fornecido pela pesquisadora. Mantém um CSV por vídeo,
sem filtrar braços, visibilidade nem frames. Os códigos do nome são metadados originais,
não resultados de auditoria visual.
"""
from __future__ import annotations

import csv
import math
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve

NOMES_PONTOS = """nose left_eye_inner left_eye left_eye_outer right_eye_inner right_eye
right_eye_outer left_ear right_ear mouth_left mouth_right left_shoulder
right_shoulder left_elbow right_elbow left_wrist right_wrist left_pinky
right_pinky left_index right_index left_thumb right_thumb left_hip right_hip
left_knee right_knee left_ankle right_ankle left_heel right_heel left_foot_index
right_foot_index""".split()
CAMPOS_VIDEO = ["video_id", "video_name", "exercise", "participant", "camera_angle", "variation", "group_code"]
CAMPOS_LANDMARKS = CAMPOS_VIDEO + [
    "frame_index", "timestamp_ms", "timestamp_source", "rotation_applied", "pose_detected",
    "landmark_index", "landmark_name", "image_x", "image_y", "image_z",
    "world_x", "world_y", "world_z", "visibility", "presence",
]
CAMPOS_RESUMO = CAMPOS_VIDEO + [
    "status", "frames_decoded", "frames_with_pose", "frames_without_pose",
    "detection_pct", "timestamp_fallback_frames", "fps_nominal", "rotation_applied", "error",
]
URL_MODELO = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
              "pose_landmarker_full/float16/1/pose_landmarker_full.task")
EXTENSOES_VIDEO = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
PADRAO_NOME = re.compile(r"E\d+_P\d+_[A-Za-z]+_[A-Za-z]+_[A-Za-z]+", re.IGNORECASE)
# 8 pontos selecionados: ombros (11,12), cotovelos (13,14), punhos (15,16) e quadris (23,24)
INDICES_8_PONTOS = [11, 12, 13, 14, 15, 16, 23, 24]


def csv_valido(caminho: Path, video_id: str, indices=INDICES_8_PONTOS) -> bool:
    """Valida estrutura básica e integridade de frames (pontos esperados por frame)."""
    if not caminho.is_file():
        return False
    esperados = set(indices)
    try:
        with caminho.open(newline="", encoding="utf-8") as arq:
            leitor = csv.DictReader(arq)
            if leitor.fieldnames != CAMPOS_LANDMARKS:
                return False
            atual, pontos, quantidade_quadros = None, set(), 0
            for linha in leitor:
                if linha["video_id"] != video_id:
                    return False
                quadro = int(linha["frame_index"])
                ponto = int(linha["landmark_index"])
                if atual is None:
                    atual = quadro
                if quadro != atual:
                    if quadro != atual + 1 or pontos != esperados:
                        return False
                    quantidade_quadros += 1
                    atual, pontos = quadro, set()
                if ponto in pontos or ponto not in esperados:
                    return False
                pontos.add(ponto)
            return quantidade_quadros >= 0 and atual is not None and pontos == esperados
    except (OSError, ValueError, KeyError, UnicodeError):
        return False


def quadro_exibicao(quadro):
    import numpy as np
    rotacao = quadro.rotation or 0
    if rotacao % 90:
        raise ValueError(f"Rotação não múltipla de 90°: {rotacao}")
    passos = int(rotacao // 90) % 4
    pixels = np.ascontiguousarray(np.rot90(quadro.to_ndarray(format="rgb24"), k=passos))
    return pixels, (-90 * passos) % 360


def extrair_video(video_id, caminho, destino, opcoes, indices=INDICES_8_PONTOS):
    import av
    import mediapipe as mp
    total = detectados = estimados = 0
    ultimo_tempo = -1
    primeiro_pts = None
    rotacoes = set()
    fps = None
    with NamedTemporaryFile(dir=destino.parent, suffix=".tmp", delete=False) as tmp:
        temporario = Path(tmp.name)
    try:
        with temporario.open("w", newline="", encoding="utf-8") as arq, av.open(str(caminho)) as fonte, \
                mp.tasks.vision.PoseLandmarker.create_from_options(opcoes) as detector:
            writer = csv.writer(arq)
            writer.writerow(CAMPOS_LANDMARKS)
            stream = fonte.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate else None
            partes = video_id.split("_")
            if len(partes) != 5:
                raise ValueError(f"Identificador inesperado: {video_id}")
            meta = [video_id, caminho.name, *partes]
            for indice, quadro in enumerate(fonte.decode(stream)):
                pts = quadro.time
                if primeiro_pts is None and pts is not None:
                    deslocamento = indice / fps if fps and fps > 0 else 0
                    primeiro_pts = pts - deslocamento
                tempo = round((pts - primeiro_pts) * 1000) if pts is not None else None
                origem = "pts"
                if tempo is None or tempo <= ultimo_tempo:
                    if not fps or not math.isfinite(fps) or fps <= 0:
                        raise ValueError("Timestamp ausente e FPS indisponível")
                    tempo = max(round(indice * 1000 / fps), ultimo_tempo + 1)
                    origem = "fps_estimated"
                    estimados += 1
                ultimo_tempo = tempo
                pixels, rotacao = quadro_exibicao(quadro)
                rotacoes.add(rotacao)
                imagem = mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels)
                resultado = detector.detect_for_video(imagem, tempo)
                tem_pose = bool(resultado.pose_landmarks)
                pontos_img = resultado.pose_landmarks[0] if tem_pose else []
                pontos_3d = resultado.pose_world_landmarks[0] if resultado.pose_world_landmarks else []
                if tem_pose and (len(pontos_img) != 33 or len(pontos_3d) != 33):
                    raise ValueError("Quantidade inesperada de pontos")
                prefixo = [*meta, indice, tempo, origem, rotacao, int(tem_pose)]
                for ponto in indices:
                    nome = NOMES_PONTOS[ponto]
                    valores = [None] * 8
                    if tem_pose:
                        a, b = pontos_img[ponto], pontos_3d[ponto]
                        valores = [a.x, a.y, a.z, b.x, b.y, b.z, a.visibility, a.presence]
                    writer.writerow([*prefixo, ponto, nome, *valores])
                total += 1
                detectados += int(tem_pose)
        if not total:
            raise ValueError("Nenhum quadro decodificado")
        os.replace(temporario, destino)
    finally:
        temporario.unlink(missing_ok=True)
    return {
        "status": "ok", "frames_decoded": total, "frames_with_pose": detectados,
        "frames_without_pose": total - detectados,
        "detection_pct": round(100 * detectados / total, 4),
        "timestamp_fallback_frames": estimados, "fps_nominal": fps,
        "rotation_applied": ";".join(map(str, sorted(rotacoes))), "error": "",
    }


def executar_extracao(pasta_videos=None, arquivo_amostra=None, pasta_saida=None,
                      forcar=False, pasta_modelo=None, indices=INDICES_8_PONTOS):
    """Extrai landmarks e reaproveita CSVs completos existentes.

    arquivo_amostra: CSV com coluna 'video_id' para processar só alguns vídeos.
    Se None, processa todos os vídeos encontrados em pasta_videos (recursivo).
    Retorna DataFrame com status por vídeo. O único download é o modelo Full do
    MediaPipe, se não existir em pasta_modelo e houver vídeo a processar.
    """
    import pandas as pd
    import caminhos

    pasta_videos = Path(pasta_videos or caminhos.VIDEOS)
    pasta_saida = Path(pasta_saida or caminhos.SAIDA)
    pasta_modelo = Path(pasta_modelo or caminhos.MODELOS)
    if not pasta_videos.is_dir():
        raise FileNotFoundError(pasta_videos)
    pasta_landmarks = pasta_saida / "landmarks"
    pasta_landmarks.mkdir(parents=True, exist_ok=True)
    arquivos = {}
    for arquivo in pasta_videos.rglob("*"):
        if arquivo.is_file() and arquivo.suffix.lower() in EXTENSOES_VIDEO:
            if not PADRAO_NOME.fullmatch(arquivo.stem):
                print(f"[ignorado] nome fora do padrão (cópia?): {arquivo.name}")
                continue
            arquivos.setdefault(arquivo.stem.upper(), []).append(arquivo)
    if arquivo_amostra:
        amostra = pd.read_csv(arquivo_amostra, dtype={"video_id": str})
        if "video_id" not in amostra:
            raise KeyError("A amostra precisa da coluna 'video_id'")
        ids = amostra["video_id"].dropna().unique().tolist()
    else:
        ids = sorted(lista[0].stem for lista in arquivos.values())

    problemas = [f"{vid}: {len(arquivos.get(vid.upper(), []))} arquivo(s)" for vid in ids
                 if len(arquivos.get(vid.upper(), [])) != 1]
    if problemas:
        raise ValueError("Vídeos ausentes ou duplicados:\n" + "\n".join(problemas))
    pendentes = [vid for vid in ids if forcar or not csv_valido(pasta_landmarks / f"{vid}.csv", vid, indices)]
    opcoes = None
    if pendentes:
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
        opcoes = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(modelo)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1)

    resumos = []
    total_ids = len(ids)
    for i, vid in enumerate(ids, 1):
        caminho = arquivos[vid.upper()][0]
        metadados = dict(zip(CAMPOS_VIDEO, [vid, caminho.name, *vid.split("_")]))
        destino = pasta_landmarks / f"{vid}.csv"
        if vid not in pendentes:
            info = {"status": "reutilizado", "error": ""}
        else:
            try:
                info = extrair_video(vid, caminho, destino, opcoes, indices)
            except Exception as e:
                info = {"status": "erro", "error": str(e)}
        resumos.append({**metadados, **info})
        print(f"[{i}/{total_ids}] {vid}: {info['status']}" + (f" — {info['error']}" if info.get('error') else ""), flush=True)
    resumo = pd.DataFrame(resumos).reindex(columns=CAMPOS_RESUMO)
    resumo.to_csv(pasta_saida / "resumo_videos.csv", index=False)
    return resumo


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Extrai landmarks MediaPipe dos vídeos MobiPhysio.")
    ap.add_argument("--videos", help="pasta dos vídeos (padrão: dados/videos)")
    ap.add_argument("--amostra", help="CSV com coluna video_id (padrão: todos os vídeos)")
    ap.add_argument("--saida", help="pasta de saída (padrão: dados/saida)")
    ap.add_argument("--forcar", action="store_true", help="reextrair mesmo se o CSV já existir")
    a = ap.parse_args()
    executar_extracao(a.videos, a.amostra, a.saida, a.forcar)
