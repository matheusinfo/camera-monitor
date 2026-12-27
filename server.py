#!/usr/bin/env python3
"""Monitor da câmera RTSP: página web com detecção de pessoas/animais.

Fluxo: FFmpeg puxa o RTSP da câmera e entrega MJPEG pelo pipe; este servidor
lê os frames, roda MobileNet-SSD, desenha as caixas, serve a página em
http://localhost:8090 e dispara uma notificação desktop.
"""

import datetime
import hashlib
import html
import hmac
import io
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections import deque
from email.header import Header
from urllib.parse import quote, unquote, urlsplit

import cv2
import numpy as np

import config
import ptz
from flask import Flask, Response, jsonify, redirect, request, send_from_directory

# ---------------------------------------------------------------- config
# O backend pode ser escolhido com VIDEO_BACKEND=auto|ffmpeg|vlc.
FFMPEG_EXE = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE_EXE = shutil.which("ffprobe") or "ffprobe"
FLATPAK_VLC = ([shutil.which("flatpak"), "run", "--command=cvlc",
                "org.videolan.VLC"] if shutil.which("flatpak") else None)
VLC_CANDIDATES = (
    r"C:\Program Files\VideoLAN\VLC\vlc.exe",
    "/mnt/c/Program Files/VideoLAN/VLC/vlc.exe",
    shutil.which("vlc") or "",
)
VLC_EXE = next((path for path in VLC_CANDIDATES if os.path.exists(path)), None)
VIDEO_BACKEND = os.environ.get("VIDEO_BACKEND", "auto").lower()
MEDIAMTX_URL = os.environ.get("MEDIAMTX_URL", "rtsp://127.0.0.1:8554/camera")
if VIDEO_BACKEND == "auto":
    VIDEO_BACKEND = "mediamtx" if os.environ.get("MEDIAMTX_URL") else (
        "vlc" if (FLATPAK_VLC or VLC_EXE) else "ffmpeg")
RTSP_URL = config.RTSP_URL     # vem do .env, fora do git
CAM_HOST = config.CAM_HOST
HTTP_PORT = 8090
APP_USER = os.environ.get("APP_USER", "")
APP_PASS = os.environ.get("APP_PASS", "")
# Atrás do Cloudflare Access: com os dois definidos, o que chega pelo tunnel traz o
# JWT do header Cf-Access-Jwt-Assertion e é validado por ele; sem o header (acesso
# direto pela rede local) vale APP_USER/APP_PASS.
CF_ACCESS_TEAM = os.environ.get("CF_ACCESS_TEAM", "")  # <team>.cloudflareaccess.com
CF_ACCESS_AUD = os.environ.get("CF_ACCESS_AUD", "")    # Application Audience (AUD) tag
NTFY_URL = os.environ.get("NTFY_URL", "")  # push no celular: https://ntfy.sh/<tópico-secreto>
NTFY_TOKEN = os.environ.get("NTFY_TOKEN", "")  # ntfy com login: token de acesso (vazio = sem login)
PUBLIC_URL = os.environ.get("PUBLIC_URL", "")  # tocar no push abre o ao vivo
# HLS do MediaMTX com o stream principal (1080p) só copiado, sem decodificar
# aqui: o modo HD do painel. O docker-entrypoint.sh define; vazio = sem HD.
HLS_URL = os.environ.get("HLS_URL", "")
FOTOS_DIR = "fotos"            # snapshot anotado de cada notificação
VIDEOS_DIR = os.path.join(FOTOS_DIR, "videos")  # clipes de 10s (mesmo volume)
VIDEO_CLIP_S = int(os.environ.get("VIDEO_CLIP_S") or "10")  # 0 desliga gravação
# Cloudflare R2 (API S3, só biblioteca padrão). Vazio = tudo fica local em fotos/.
R2_ACCOUNT_ID = os.environ.get("R2_ACCOUNT_ID", "").strip()
R2_BUCKET = os.environ.get("R2_BUCKET", "").strip()
R2_ACCESS_KEY_ID = os.environ.get("R2_ACCESS_KEY_ID", "").strip()
R2_SECRET_ACCESS_KEY = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
R2_ENABLED = bool(R2_ACCOUNT_ID and R2_BUCKET and R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY)
R2_HOST = f"{R2_ACCOUNT_ID}.r2.cloudflarestorage.com" if R2_ACCOUNT_ID else ""
R2_DELETE_LOCAL = os.environ.get("R2_DELETE_LOCAL", "1") != "0"
R2_URL_EXPIRES_S = int(os.environ.get("R2_URL_EXPIRES_S") or "900")
R2_CACHE_TTL_S = 300
# Foto e clipe de alerta: AAAAMMDD_HHMMSS_categoria.{jpg,mp4} (save_events)
FOTO_RE = re.compile(r"(\d{8})_(\d{6})_(pessoa|animal|veiculo)\.jpg")
VIDEO_RE = re.compile(r"(\d{8})_(\d{6})_(pessoa|animal|veiculo)\.mp4")
# Histórico do painel junto das fotos, no mesmo volume: sobrevive a reiniciar o
# container ou o aparelho (antes era só memória e o painel voltava vazio).
EVENTS_FILE = os.path.join(FOTOS_DIR, "eventos.jsonl")
EVENTS_MAX = 10                # alertas no painel; todos ficam em /historico
# A detecção roda em thread própria sobre o frame mais recente, então o vídeo não
# trava enquanto ela pensa (num Pi 3 uma análise custa ~2,5s). Estes dois são o
# botão de CPU: pausa entre análises e threads do OpenCV (0 = todas).
DETECT_INTERVAL_S = float(os.environ.get("DETECT_INTERVAL_S") or "0.4")
DETECT_THREADS = int(os.environ.get("DETECT_THREADS") or "0")
DETECT_NICE = int(os.environ.get("DETECT_NICE") or "10")
# Quadros/s que o FFmpeg entrega. Cada um custa a miniatura do movimento e, se
# alguém assiste, conversão para BGR, JPEG e envio; a detecção usa ~1 a cada
# 4,5 s no Pi 3 e não sente.
VIDEO_FPS = int(os.environ.get("VIDEO_FPS") or "8")
# Só roda o MobileNet quando a cena muda: precisa de uma mancha contínua de
# mudança com MOTION_BLOB px (miniatura 160x90). Contar pixels soltos não
# servia: chuva muda 0,1-0,6% da cena em pingos de até 22 px e disparava
# análise sem parar; pessoa (até atrás da grade) dá mancha mediana de 263 px.
# 0 desliga o filtro. Parado, analisa mesmo assim a cada MOTION_IDLE_S para não
# perder quem ficou imóvel.
MOTION_BLOB = int(os.environ.get("MOTION_BLOB") or "40")
MOTION_IDLE_S = 10
# 1 = além do frame inteiro, analisa recortes (acha pessoa pequena ou atrás de
# grade; custa ~15x mais CPU por análise). Deixe 0 no Raspberry Pi.
DETECT_TILES = os.environ.get("DETECT_TILES", "0") == "1"
# Onde o monitor roda, no título do painel (ex.: "Echo Show"). Vazio não mostra.
PAINEL_LOCAL = os.environ.get("PAINEL_LOCAL", "")
# Detector: "yolox" (YOLOX-Tiny, COCO, padrão) ou "mobilenet" (MobileNet-SSD,
# VOC, o antigo). Nas 300 fotos de alerta da Echo (2026-11-09, rotuladas uma a
# uma): YOLOX vê 273 das 284 pessoas reais, MobileNet 251; YOLOX não gera
# pessoa na chuva nem em quadro corrompido, nem os "ônibus" falsos no portão.
# Custo na Echo (1 thread): 0,80 s contra 0,73 s. O Pi 3 fica no MobileNet
# (compose.pi.yaml): o YOLOX não foi medido lá.
DETECT_MODEL = os.environ.get("DETECT_MODEL", "yolox").lower()
YOLOX = DETECT_MODEL != "mobilenet"
# Pessoa atrás da grade do portão sai com 0,25-0,45 no MobileNet (barras cortam
# o corpo); portão vazio não dá nada nem no piso do modelo, 0,25 (medido de dia
# no Pi, 2026-10). No YOLOX a curva é plana (0,25: 273 reais; 0,35: 268): 0,35
# deixa folga para falso ao vivo. Falso alarme à noite? Suba PESSOA_MIN. Animal
# fica alto: alucinação.
CONFIDENCE_MIN = {"pessoa": float(os.environ.get("PESSOA_MIN") or ("0.35" if YOLOX else "0.25")),
                  "animal": 0.65,
                  # o portão fechado já saiu "carro 0,29" de dia: o log mostra
                  # cada veículo visto, com a confiança
                  "veiculo": float(os.environ.get("CARRO_MIN") or "0.5")}
# Moto e carro na rua aparecem entre as grades, mas longe: a base da caixa fica
# no meio do quadro. Quem chega no portão está perto, e a caixa desce até o pé
# da imagem (Echo, 2026-11: rua com base em 44-56% da altura, portão em
# 86-100%). Depende do enquadramento: se o PTZ passar a olhar a rua de cima,
# reveja. 0 desliga.
PESSOA_BASE_MIN = float(os.environ.get("PESSOA_BASE_MIN") or "0.7")
# Chuva na lente vira caixa de pessoa do topo ao pé do quadro (MobileNet:
# 0,25-0,53, à noite no IR e de dia). Pessoa de verdade, até de corpo inteiro
# no portão, não encosta nas duas bordas; colada na câmera, sai acima de 0,8.
# O YOLOX não gerou pessoa na chuva, e pessoa real do topo ao pé sai 0,78-0,91.
PESSOA_ALTA_MIN = 0.5 if YOLOX else 0.6
# Visita: o 1º alerta de uma categoria abre a visita e manda o push; enquanto
# ela continuar aparecendo, sem sumir por mais de VISITA_FIM_S, entra mais uma
# foto a cada FOTO_VISITA_S, sem push. Antes era um push a cada 20 s: na Echo
# (2026-11) 300 fotos vieram de 123 visitas, e uma de 12 min mandou 35 pushes.
VISITA_FIM_S = int(os.environ.get("VISITA_FIM_S") or "90")
FOTO_VISITA_S = 20
# Heartbeat: GET nesta URL a cada HEARTBEAT_S enquanto o vídeo chega (ex.: um
# check do healthchecks.io). Se a Echo desligar, travar ou perder a rede, os
# pings param e o serviço avisa: o push "Câmera sem imagem" sai daqui mesmo e
# não chega nesses casos. Vazio desliga.
HEARTBEAT_URL = os.environ.get("HEARTBEAT_URL", "")
HEARTBEAT_S = 300
# nº de análises seguidas antes de notificar. No Pi 3 cada análise leva ~4,5s:
# com 3 para pessoa, quem para alguns segundos no portão nunca notificava. O 3
# fica para animal, que é onde o modelo alucina (carro/grade vira "pássaro").
STREAK_MIN = {"pessoa": 1, "animal": 3}
AUDIO_RATE = 16000             # SDP da câmera: a=rtpmap:8 PCMA/16000 (G.711 A-law)
STATIC_AFTER_S = 45            # caixa parada por mais que isso = cenário (ex.: carro
                               # atrás do portão que o modelo chama de "pássaro")
MAX_ANIMAL_AREA = 0.06         # animal ocupando mais que isso do frame é alucinação:
                               # o modelo chama carro/grade de "pássaro" com 80%.
                               # Calibrado p/ esta câmera (falsos medidos: 9%-65%);
                               # se um bicho real colado no portão for ignorado, suba.


# Carro que fica parado no mesmo lugar, em qualquer ponto da imagem (garagem,
# rampa do portão, rua). O da rua que só passa muda de lugar a cada análise e
# não junta CARRO_PARADO_S num lugar só. Vazio ou 0 desliga: veículo nem é
# detectado.
CARRO_PARADO_S = int(os.environ.get("CARRO_PARADO_S") or "0")  # no mesmo lugar até avisar
CARRO_VEZES = 3                # e visto em pelo menos tantas análises
CARRO_IOU = 0.5                # caixa que cobre a anterior tanto assim = mesmo lugar
CARRO_FALHA_S = 30             # sumiu mais que isso antes de avisar: recomeça a contar
CARRO_SAIU_S = 300             # já avisado e sumido por isso: esquece, pode avisar de novo
MAX_CARRO_AREA = 0.85          # caixa do quadro quase inteiro é alucinação: pessoa
                               # colada na câmera saiu "ônibus 0,68" em (0,0)-(1,1)

VOC_CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat", "bottle",
               "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
               "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
               "train", "tvmonitor"]
# COCO (YOLOX) usa motorcycle e tem truck (picape e van saem assim); VOC
# (MobileNet) usa motorbike. Elefante, urso, zebra e girafa ficam de fora.
COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush")
LABELS_PT = {"person": "Pessoa", "bird": "Pássaro", "cat": "Gato",
             "cow": "Vaca", "dog": "Cachorro", "horse": "Cavalo",
             "sheep": "Ovelha", "car": "Carro", "bus": "Ônibus",
             "motorbike": "Moto", "motorcycle": "Moto", "truck": "Caminhão"}
CATEGORY = {"person": "pessoa"} | {k: "animal" for k in
            ("bird", "cat", "cow", "dog", "horse", "sheep")}
if CARRO_PARADO_S > 0:
    CATEGORY |= {k: "veiculo" for k in ("car", "bus", "motorbike", "motorcycle", "truck")}
BOX_COLOR = {"pessoa": (80, 180, 255), "animal": (120, 255, 120),
             "veiculo": (255, 190, 80)}  # BGR

net = (cv2.dnn.readNet("yolox_tiny.onnx") if YOLOX else
       cv2.dnn.readNetFromCaffe("MobileNetSSD_deploy.prototxt",
                                "MobileNetSSD_deploy.caffemodel"))
if DETECT_THREADS:
    cv2.setNumThreads(DETECT_THREADS)

app = Flask(__name__)
START_TIME = time.time()
frame_times = deque(maxlen=24)
state = {
    "jpeg": None,               # último frame anotado (bytes)
    "detections": [],           # detecções do último frame analisado
    "events": deque(maxlen=EVENTS_MAX), # visitas no painel (todas em /historico)
    "connected": False,
    "espectadores": 0,          # conexões abertas em /stream
}
lock = threading.Lock()


def ler_eventos(arquivo=None):
    """Linhas do eventos.jsonl, uma por foto de alerta, da mais antiga à mais
    nova; None se o arquivo não existe."""
    try:
        with open(arquivo or EVENTS_FILE, encoding="utf-8") as f:
            linhas = f.read().splitlines()
    except FileNotFoundError:
        return None
    eventos = []
    for linha in linhas:
        try:
            eventos.append(json.loads(linha))
        except ValueError:
            pass  # linha pela metade de um desligamento no meio da escrita
    return eventos


def painel_adiciona(ev):
    """Lista do painel: uma linha por visita, com o total de fotos dela. Chamar
    com o lock (ou antes das threads subirem)."""
    for e in state["events"]:
        if e.get("visita") == ev["visita"]:
            e["fotos"] = e.get("fotos", 1) + 1
            return
    state["events"].appendleft(dict(ev, fotos=1))


def load_events():
    """Põe as EVENTS_MAX visitas mais recentes no painel. O arquivo fica inteiro:
    guarda as caixas e a confiança de cada foto, que ela não mostra."""
    eventos = ler_eventos()
    if eventos is None:
        return
    for ev in eventos:
        ev_painel = {k: v for k, v in ev.items() if k not in ("dets", "quadro", "modelo", "gravando")}
        # linhas de antes das visitas (2026-11-09): cada foto é uma visita
        ev_painel.setdefault("visita", (ev.get("photo") or "")[:-4] or ev.get("time"))
        painel_adiciona(ev_painel)
    with open(EVENTS_FILE + ".tmp", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(ev, ensure_ascii=False) + "\n" for ev in eventos)
    os.replace(EVENTS_FILE + ".tmp", EVENTS_FILE)


load_events()


# ------------------------------------------------------------ Cloudflare R2
# Cliente S3 mínimo (AWS SigV4) só com stdlib: evita boto3 na Echo Show e mantém
# o bucket privado (o navegador recebe URL assinada temporária após o Access).
r2_lock = threading.Lock()
r2_cache = {"fotos": {}, "videos": {}, "sync_ts": 0.0}
r2_upload_queue = queue.Queue()
_r2_inflight = set()


def _r2_hmac(key, msg):
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _r2_signing_key(datestamp, secret=None):
    k = _r2_hmac(("AWS4" + (secret or R2_SECRET_ACCESS_KEY)).encode("utf-8"), datestamp)
    k = _r2_hmac(k, "auto")
    k = _r2_hmac(k, "s3")
    return _r2_hmac(k, "aws4_request")


def r2_request(method, key="", query=None, body=b"", content_type=None,
               cache_control=None, timeout=30):
    now = datetime.datetime.now(datetime.timezone.utc)
    amzdate = now.strftime("%Y%m%dT%H%M%SZ")
    datestamp = now.strftime("%Y%m%d")
    payload_hash = hashlib.sha256(body).hexdigest()
    path = f"/{R2_BUCKET}" + (f"/{quote(key, safe='/')}" if key else "")
    qs = "&".join(f"{quote(k, safe='')}={quote(str(v), safe='')}"
                  for k, v in sorted((query or {}).items()))
    headers = {"host": R2_HOST, "x-amz-content-sha256": payload_hash,
               "x-amz-date": amzdate}
    if content_type:
        headers["content-type"] = content_type
    if cache_control:
        headers["cache-control"] = cache_control
    signed_h = ";".join(sorted(headers))
    canon_h = "".join(f"{k}:{headers[k]}\n" for k in sorted(headers))
    canon_req = f"{method}\n{path}\n{qs}\n{canon_h}\n{signed_h}\n{payload_hash}"
    scope = f"{datestamp}/auto/s3/aws4_request"
    sts = (f"AWS4-HMAC-SHA256\n{amzdate}\n{scope}\n"
           f"{hashlib.sha256(canon_req.encode('utf-8')).hexdigest()}")
    sig = hmac.new(_r2_signing_key(datestamp), sts.encode("utf-8"),
                   hashlib.sha256).hexdigest()
    req_headers = {
        "X-Amz-Date": amzdate,
        "X-Amz-Content-Sha256": payload_hash,
        "Authorization": (f"AWS4-HMAC-SHA256 Credential={R2_ACCESS_KEY_ID}/{scope}, "
                          f"SignedHeaders={signed_h}, Signature={sig}"),
    }
    if content_type:
        req_headers["Content-Type"] = content_type
    if cache_control:
        req_headers["Cache-Control"] = cache_control
    url = f"https://{R2_HOST}{path}" + (f"?{qs}" if qs else "")
    req = urllib.request.Request(url, data=body if method in ("PUT", "POST") else None,
                                 headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def r2_presign(key, expires=None, now=None, bucket=None, host=None,
               access_key=None, secret_key=None):
    """URL assinada (GET) para o navegador baixar foto/vídeo direto do R2."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    exp = int(expires or R2_URL_EXPIRES_S)
    amzdate = now.strftime("%Y%m%dT%H%M%SZ")
    datestamp = now.strftime("%Y%m%d")
    scope = f"{datestamp}/auto/s3/aws4_request"
    b = bucket or R2_BUCKET
    h = host or R2_HOST
    ak = access_key or R2_ACCESS_KEY_ID
    path = f"/{b}/{quote(key, safe='/')}"
    params = {
        "X-Amz-Algorithm": "AWS4-HMAC-SHA256",
        "X-Amz-Credential": f"{ak}/{scope}",
        "X-Amz-Date": amzdate,
        "X-Amz-Expires": str(exp),
        "X-Amz-SignedHeaders": "host",
    }
    qs = "&".join(f"{quote(k, safe='')}={quote(v, safe='')}"
                  for k, v in sorted(params.items()))
    canon_req = f"GET\n{path}\n{qs}\nhost:{h}\n\nhost\nUNSIGNED-PAYLOAD"
    sts = (f"AWS4-HMAC-SHA256\n{amzdate}\n{scope}\n"
           f"{hashlib.sha256(canon_req.encode('utf-8')).hexdigest()}")
    sig = hmac.new(_r2_signing_key(datestamp, secret_key), sts.encode("utf-8"),
                   hashlib.sha256).hexdigest()
    return f"https://{h}{path}?{qs}&X-Amz-Signature={sig}"


def _r2_parse_list(xml_bytes):
    """Lê resposta ListObjectsV2 -> ([(key, size)], next_continuation_token)."""
    root = ET.fromstring(xml_bytes)
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}", 1)[0] + "}"
    itens = []
    for c in root.findall(f"{ns}Contents"):
        k = c.findtext(f"{ns}Key")
        s = c.findtext(f"{ns}Size") or "0"
        if k:
            itens.append((k, int(s)))
    trunc = (root.findtext(f"{ns}IsTruncated") or "").lower() == "true"
    nxt = root.findtext(f"{ns}NextContinuationToken") if trunc else None
    return itens, nxt


def r2_list(prefix):
    """Lista objetos sob prefix (ex.: 'fotos/') -> {nome: tamanho_bytes}."""
    out, token = {}, None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        _, body = r2_request("GET", "", query=q, timeout=30)
        itens, token = _r2_parse_list(body)
        for k, sz in itens:
            if k.startswith(prefix):
                nome = k[len(prefix):]
                if nome and "/" not in nome:
                    out[nome] = sz
        if not token:
            break
    return out


def r2_sync_cache(force=False):
    if not R2_ENABLED:
        return
    agora = time.time()
    with r2_lock:
        if not force and r2_cache["sync_ts"] and agora - r2_cache["sync_ts"] < R2_CACHE_TTL_S:
            return
    try:
        fotos = r2_list("fotos/")
        videos = r2_list("videos/")
    except OSError as e:
        print(f"R2 list falhou: {e}", flush=True)
        return
    with r2_lock:
        r2_cache["fotos"].update(fotos)
        r2_cache["videos"].update(videos)
        if force:
            r2_cache["fotos"] = fotos
            r2_cache["videos"] = videos
        r2_cache["sync_ts"] = time.time()
    _vincular_videos_painel()


def _vincular_videos_painel():
    """Garante que visitas recentes no painel mostrem o vídeo após reiniciar."""
    vids = todos_videos()
    if not vids:
        return
    with lock:
        for e in state["events"]:
            v = e.get("video") or f"{e.get('visita', '')}.mp4"
            if v in vids and not e.get("gravando"):
                e["video"] = v


def r2_upload_file(pasta, nome, caminho):
    """Envia arquivo local ao R2; com R2_DELETE_LOCAL remove o local após 200."""
    if not R2_ENABLED or not os.path.isfile(caminho):
        return False
    ctype = "video/mp4" if pasta == "videos" else "image/jpeg"
    with open(caminho, "rb") as f:
        dados = f.read()
    if not dados:
        return False
    r2_request("PUT", f"{pasta}/{nome}", body=dados, content_type=ctype,
               cache_control="private, max-age=31536000, immutable", timeout=60)
    with r2_lock:
        r2_cache[pasta][nome] = len(dados)
    if R2_DELETE_LOCAL:
        try:
            os.remove(caminho)
        except OSError:
            pass
    return True


def r2_enfileirar(pasta, nome, caminho):
    if not R2_ENABLED:
        return
    chave = (pasta, nome)
    with r2_lock:
        if chave in _r2_inflight:
            return
        _r2_inflight.add(chave)
    r2_upload_queue.put((pasta, nome, caminho))


def _r2_varrer_locais():
    """Enfileira fotos/vídeos locais pendentes (ex.: queda temporária de rede)."""
    if not R2_ENABLED:
        return
    for pasta, diretorio, rx in (("fotos", FOTOS_DIR, FOTO_RE),
                                 ("videos", VIDEOS_DIR, VIDEO_RE)):
        if not os.path.isdir(diretorio):
            continue
        for nome in sorted(os.listdir(diretorio)):
            if not rx.fullmatch(nome):
                continue
            caminho = os.path.join(diretorio, nome)
            try:
                sz = os.path.getsize(caminho)
            except OSError:
                continue
            with r2_lock:
                ja_no_r2 = r2_cache[pasta].get(nome) == sz
            if ja_no_r2:
                if R2_DELETE_LOCAL:
                    try:
                        os.remove(caminho)
                    except OSError:
                        pass
                continue
            r2_enfileirar(pasta, nome, caminho)


def r2_sync_loop():
    """Sincroniza o cache inicial do R2 e envia fotos/vídeos em segundo plano."""
    r2_sync_cache(force=True)
    _r2_varrer_locais()
    ultimo_varrido = time.time()
    while True:
        try:
            pasta, nome, caminho = r2_upload_queue.get(timeout=60)
            try:
                if os.path.isfile(caminho):
                    r2_upload_file(pasta, nome, caminho)
            except OSError as e:
                print(f"R2 upload falhou ({pasta}/{nome}): {e}", flush=True)
            finally:
                with r2_lock:
                    _r2_inflight.discard((pasta, nome))
        except queue.Empty:
            pass
        if R2_DELETE_LOCAL and time.time() - ultimo_varrido >= 60:
            ultimo_varrido = time.time()
            _r2_varrer_locais()


def todas_fotos():
    """União de fotos locais (pendentes ou modo local) e fotos no R2."""
    r2_sync_cache()
    nomes = set()
    if os.path.isdir(FOTOS_DIR):
        for nome in os.listdir(FOTOS_DIR):
            if FOTO_RE.fullmatch(nome):
                nomes.add(nome)
    if R2_ENABLED:
        with r2_lock:
            nomes.update(k for k in r2_cache["fotos"] if FOTO_RE.fullmatch(k))
    return sorted(nomes)


def todos_videos():
    """Mapa {nome.mp4: tamanho_bytes} somando vídeos locais e do R2."""
    r2_sync_cache()
    vids = {}
    if R2_ENABLED:
        with r2_lock:
            for k, sz in r2_cache["videos"].items():
                if VIDEO_RE.fullmatch(k):
                    vids[k] = sz
    if os.path.isdir(VIDEOS_DIR):
        for nome in os.listdir(VIDEOS_DIR):
            if VIDEO_RE.fullmatch(nome):
                try:
                    vids[nome] = os.path.getsize(os.path.join(VIDEOS_DIR, nome))
                except OSError:
                    pass
    return vids


# ------------------------------------------------------------ gravação de clipes
_gravando_lock = threading.Lock()
_gravacao_ativa = {"nome": None, "visitas": set()}
_stream_codec = [None]


def _video_src():
    return MEDIAMTX_URL if VIDEO_BACKEND == "mediamtx" else RTSP_URL


def _detectar_codec(src):
    if _stream_codec[0] is not None:
        return _stream_codec[0]
    try:
        r = subprocess.run(
            [FFPROBE_EXE, "-v", "error", "-rtsp_transport", "tcp",
             "-select_streams", "v:0", "-show_entries", "stream=codec_name",
             "-of", "default=nw=1:nk=1", src],
            capture_output=True, text=True, timeout=10)
        codec = r.stdout.strip().splitlines()[0].lower() if r.stdout.strip() else ""
        if codec:
            _stream_codec[0] = codec
    except (OSError, subprocess.SubprocessError):
        pass
    return _stream_codec[0] or "hevc"


def _gravar_clipe(nome):
    os.makedirs(VIDEOS_DIR, exist_ok=True)
    raw = os.path.join(VIDEOS_DIR, f".raw_{nome}")
    tmp = os.path.join(VIDEOS_DIR, f".{nome}")
    final = os.path.join(VIDEOS_DIR, nome)
    src = _video_src()
    codec = _detectar_codec(src)
    # Captura com -c:v copy (quase 0% CPU); se o stream for H.265, converte em
    # seguida para H.264 (yuv420p) com prioridade mínima (nice 19, 1 thread,
    # ~2 s na Echo) para tocar em qualquer navegador (Chrome no Linux, Firefox, etc.).
    converter = codec != "h264"
    dur_captura = VIDEO_CLIP_S + 2 if converter else VIDEO_CLIP_S
    tag = ["-tag:v", "hvc1"] if codec == "hevc" else []
    alvo_captura = raw if converter else tmp
    cmd = [FFMPEG_EXE, "-hide_banner", "-loglevel", "error",
           "-rtsp_transport", "tcp", "-i", src,
           "-t", str(dur_captura), "-an", "-c:v", "copy", *tag,
           "-movflags", "+faststart", "-f", "mp4", "-y", alvo_captura]
    ok = False
    try:
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                           timeout=dur_captura + 25)
        if r.returncode == 0 and os.path.isfile(alvo_captura) and os.path.getsize(alvo_captura) > 1024:
            if converter:
                low_prio = (lambda: os.setpriority(os.PRIO_PROCESS, 0, 19)) if hasattr(os, "setpriority") else None
                rc = subprocess.run(
                    [FFMPEG_EXE, "-hide_banner", "-loglevel", "error",
                     "-i", raw, "-t", str(VIDEO_CLIP_S), "-an",
                     "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                     "-pix_fmt", "yuv420p", "-threads", "1",
                     "-movflags", "+faststart", "-f", "mp4", "-y", tmp],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                    preexec_fn=low_prio, timeout=VIDEO_CLIP_S + 45)
                if rc.returncode != 0 or not os.path.isfile(tmp) or os.path.getsize(tmp) <= 1024:
                    # fallback: mantém o H.265 copiado para não perder a gravação
                    os.replace(raw, tmp)
            sz = os.path.getsize(tmp)
            os.replace(tmp, final)
            ok = True
            print(f"vídeo gravado: {nome} ({sz // 1024} KB)", flush=True)
            if R2_ENABLED:
                r2_enfileirar("videos", nome, final)
        else:
            err = r.stderr.decode(errors="replace").strip().splitlines()[-1:] if r.stderr else []
            print(f"gravação falhou ({nome}): {' '.join(err) or r.returncode}", flush=True)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"gravação falhou ({nome}): {e}", flush=True)
    finally:
        for p in (raw, tmp):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        with _gravando_lock:
            visitas_alvo = set(_gravacao_ativa["visitas"])
            _gravacao_ativa["nome"] = None
            _gravacao_ativa["visitas"] = set()
        with lock:
            for e in state["events"]:
                if e.get("visita") in visitas_alvo or e.get("video") == nome:
                    e.pop("gravando", None)
                    if ok:
                        e["video"] = nome
                    elif e.get("video") == nome:
                        e.pop("video", None)


def iniciar_gravacao(nome, visita):
    """Dispara a gravação de VIDEO_CLIP_S em segundo plano; reaproveita se já há uma ativa."""
    if VIDEO_CLIP_S <= 0:
        return None
    with _gravando_lock:
        if _gravacao_ativa["nome"] is not None:
            _gravacao_ativa["visitas"].add(visita)
            return _gravacao_ativa["nome"]
        _gravacao_ativa["nome"] = nome
        _gravacao_ativa["visitas"] = {visita}
    threading.Thread(target=_gravar_clipe, args=(nome,), daemon=True).start()
    return nome


# Modo "em casa": as fotos continuam, o push no celular não. "horario" = em
# casa só entre inicio e fim (pode virar a meia-noite, ex.: 22:00-07:00). Fica
# em fotos/, no volume, para sobreviver a reiniciar; muda pelo painel.
MODO_JSON = os.path.join(FOTOS_DIR, ".modo.json")
HORA_RE = re.compile(r"([01]\d|2[0-3]):[0-5]\d")
modo = {"modo": "armado", "inicio": "07:00", "fim": "22:00"}


def modo_valido(d):
    """O modo pedido, completo, ou None se veio algo errado."""
    if not isinstance(d, dict) or d.get("modo") not in ("armado", "em_casa", "horario"):
        return None
    novo = dict(modo, modo=d["modo"])
    for k in ("inicio", "fim"):
        if k in d:
            if not isinstance(d[k], str) or not HORA_RE.fullmatch(d[k]):
                return None
            novo[k] = d[k]
    return novo


try:
    with open(MODO_JSON, encoding="utf-8") as f:
        modo.update(modo_valido(json.load(f)) or {})
except (OSError, ValueError):
    pass


def push_ligado(agora=None):
    """Manda push de alerta agora? Os de saúde do vídeo vão sempre."""
    if modo["modo"] != "horario":
        return modo["modo"] == "armado"
    hm = time.strftime("%H:%M", time.localtime(agora))
    ini, fim = modo["inicio"], modo["fim"]
    em_casa = ini <= hm < fim if ini <= fim else (hm >= ini or hm < fim)
    return not em_casa

if CF_ACCESS_TEAM and CF_ACCESS_AUD:
    import jwt
    cf_jwks = jwt.PyJWKClient(
        f"https://{CF_ACCESS_TEAM}.cloudflareaccess.com/cdn-cgi/access/certs")


def cf_access_ok():
    token = request.headers.get("Cf-Access-Jwt-Assertion", "")
    try:
        key = cf_jwks.get_signing_key_from_jwt(token).key
        jwt.decode(token, key, algorithms=["RS256"], audience=CF_ACCESS_AUD)
        return True
    except jwt.PyJWTError:
        return False


def outro_site():
    """Pedido que muda algo (PTZ, posições, modo, rótulos, /test) vindo de outra
    página? O navegador manda o login Basic (e o cookie do Access) junto de um
    form ou fetch de qualquer site: sem isto, uma página maliciosa aberta por
    quem está logado poderia virar a câmera para o lado. curl não manda
    Sec-Fetch-Site nem Origin e passa."""
    if request.method in ("GET", "HEAD", "OPTIONS") and request.path != "/test":
        return False
    site = request.headers.get("Sec-Fetch-Site")
    if site is not None:
        return site not in ("same-origin", "none")
    origem = request.headers.get("Origin")   # navegador antigo, sem Sec-Fetch-*
    return bool(origem) and urlsplit(origem).netloc != request.host


@app.before_request
def require_login():
    if request.path in ("/healthz", "/favicon.svg", "/favicon.ico"):
        return None
    if outro_site():
        return "pedido de outro site recusado", 403
    if CF_ACCESS_TEAM and CF_ACCESS_AUD and "Cf-Access-Jwt-Assertion" in request.headers:
        return None if cf_access_ok() else ("acesso pelo Cloudflare Access", 403)
    auth = request.authorization
    valid = (auth is not None
             and hmac.compare_digest(auth.username, APP_USER)
             and hmac.compare_digest(auth.password, APP_PASS))
    if not APP_USER or not APP_PASS or not valid:
        return Response("autenticacao necessaria", 401,
                        {"WWW-Authenticate": 'Basic realm="Camera Monitor"'})


@app.route("/healthz")
def healthz():
    """Sempre 200 (o healthcheck do Docker só quer saber se o app responde; o
    cloudflared espera por ele), com o estado do vídeo no texto: o
    deploy-echo.sh espera o "ok"."""
    parado = int(time.time() - saude["ultimo_quadro"])
    if parado > 15:
        return f"sem vídeo há {parado} s"
    return "ok" if state["connected"] else "aguardando vídeo"


def ntfy_headers(title, msg, jpg=None):
    headers = {"Title": Header(title, "utf-8").encode(),
               "Message": Header(msg, "utf-8").encode(),
               "Priority": "high", "Tags": "rotating_light"}
    if jpg:
        headers["Filename"] = "foto.jpg"
    if PUBLIC_URL:
        headers["Click"] = PUBLIC_URL
        headers["Actions"] = f"view, Ao vivo, {PUBLIC_URL}"
    if NTFY_TOKEN:            # ntfy próprio com controle de acesso
        headers["Authorization"] = f"Bearer {NTFY_TOKEN}"
    return headers


def phone_notify(title, msg, jpg=None):
    """Push via ntfy (app no celular), com a foto anexada. Em thread: rede lenta
    não pode segurar o loop de captura."""
    if not NTFY_URL:
        return
    headers = ntfy_headers(title, msg, jpg)

    def send():
        try:
            urllib.request.urlopen(urllib.request.Request(
                NTFY_URL, data=jpg or msg.encode(), headers=headers), timeout=15)
        except OSError as e:
            print(f"ntfy falhou: {e}", flush=True)
    threading.Thread(target=send, daemon=True).start()


def desktop_notify(title: str, msg: str) -> None:
    """Envia notificação nativa no Windows, Linux ou WSL."""
    if os.name == "nt":
        ps = ("Add-Type -AssemblyName System.Windows.Forms; "
              f"[System.Windows.Forms.MessageBox]::Show('{msg}', '{title}')")
        try:
            subprocess.Popen(["powershell.exe", "-NoProfile", "-Command", ps],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            pass
        return
    try:
        subprocess.Popen(["notify-send", title, msg],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        pass


def pessoa_ignorada(box, conf, H, fundo):
    """Motivo para descartar a caixa de pessoa (coordenadas do quadro), ou None.
    fundo: borda de baixo do recorte analisado. Caixa cortada por ela não diz
    onde estão os pés."""
    if box[1] <= 0.03 * H and box[3] >= 0.97 * H and conf < PESSOA_ALTA_MIN:
        return "do topo ao pé, chuva na lente"
    if box[3] < PESSOA_BASE_MIN * H and box[3] < fundo - 0.03 * H:
        return "longe, na rua"
    return None


# YOLOX-Tiny (Megvii, Apache-2.0, LICENSE-YOLOX), release oficial 0.1.1rc0.
# Entrada 320x192 (16:9, múltiplo de 32): o quadro 640x360 cabe inteiro, sem
# espremer. 416x256 vê o mesmo e custa 1,7x.
YOLOX_ENTRADA = (320, 192)     # largura, altura
YOLOX_PISO = 0.15              # nada abaixo disso sai do inferir
YOLOX_NMS = 0.45


def _yolox_grade(w, h):
    """Centro (em células) e passo de cada saída, na ordem do YOLOX: 8, 16, 32."""
    grades, passos = [], []
    for s in (8, 16, 32):
        yv, xv = np.mgrid[0:h // s, 0:w // s]
        grades.append(np.c_[xv.ravel(), yv.ravel()])
        passos.append(np.full((xv.size, 1), s))
    return (np.concatenate(grades).astype(np.float32),
            np.concatenate(passos).astype(np.float32))


YOLOX_GRADE, YOLOX_PASSO = _yolox_grade(*YOLOX_ENTRADA)


def inferir_yolox(view):
    """YOLOX quer BGR 0-255 sem normalizar, com borda 114 à direita e embaixo
    (letterbox no canto). NMS por classe."""
    W, H = YOLOX_ENTRADA
    h, w = view.shape[:2]
    sc = min(W / w, H / h)
    nw, nh = int(round(w * sc)), int(round(h * sc))
    img = np.full((H, W, 3), 114, np.uint8)
    img[:nh, :nw] = cv2.resize(view, (nw, nh), interpolation=cv2.INTER_LINEAR)
    net.setInput(cv2.dnn.blobFromImage(img))
    out = net.forward()[0]                                   # (N, 85)
    scores = out[:, 4:5] * out[:, 5:]                        # objeto x classe
    cls = scores.argmax(1)
    conf = scores[np.arange(len(cls)), cls]
    m = conf >= YOLOX_PISO
    if not m.any():
        return []
    out, cls, conf = out[m], cls[m], conf[m]
    xy = (out[:, :2] + YOLOX_GRADE[m]) * YOLOX_PASSO[m]
    wh = np.exp(out[:, 2:4]) * YOLOX_PASSO[m]
    caixas = np.c_[xy - wh / 2, xy + wh / 2] / sc            # px do recorte
    desloc = cls[:, None].astype(np.float32) * 10000         # classes não se cobrem no NMS
    xywh = np.c_[caixas[:, :2] + desloc, caixas[:, 2:] - caixas[:, :2]]
    keep = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), conf.tolist(),
                                     YOLOX_PISO, YOLOX_NMS)).ravel()
    return [(COCO_CLASSES[cls[i]], float(conf[i]), max(0.0, caixas[i][0]),
             max(0.0, caixas[i][1]), min(float(w), caixas[i][2]), min(float(h), caixas[i][3]))
            for i in keep]


def inferir(view):
    """Modelo num recorte: [(classe, conf, x1, y1, x2, y2)] em px do recorte."""
    if YOLOX:
        return inferir_yolox(view)
    h, w = view.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(view, (300, 300)),
                                 0.007843, (300, 300), 127.5)
    net.setInput(blob)
    out = net.forward()
    return [(VOC_CLASSES[int(o[1])], float(o[2]), *(o[3:7] * (w, h, w, h)))
            for o in out[0, 0]]


def descartar(cat, conf, box, W, H, fundo):
    """Motivo para a caixa (px do quadro W x H) não alertar, ou None. fundo:
    borda de baixo do recorte analisado. Também serve para o test_detect.py
    reaplicar os filtros de hoje nas caixas gravadas no eventos.jsonl."""
    area = (box[2] - box[0]) * (box[3] - box[1]) / (W * H)
    if cat == "veiculo" and area > MAX_CARRO_AREA:
        return "quadro inteiro"
    if cat == "pessoa":
        motivo = pessoa_ignorada(box, conf, H, fundo)
        if motivo:
            return motivo
    if conf < CONFIDENCE_MIN[cat]:
        return "abaixo do limiar"
    if cat == "animal" and area > MAX_ANIMAL_AREA:
        return "grande demais"
    return None


def detect_view(frame, x0, y0, size_w, size_h, veiculos=True):
    """Roda o modelo num recorte e devolve as caixas em coordenadas do frame.

    veiculos=False ignora carro/ônibus/moto: são grandes, o quadro inteiro já os
    vê, e no recorte a caixa sai cortada (mudaria de lugar entre análises)."""
    H, W = frame.shape[:2]
    found = []
    for cls, conf, *xyxy in inferir(frame[y0:y0 + size_h, x0:x0 + size_w]):
        cat = CATEGORY.get(cls)
        if cat is None or (cat == "veiculo" and not veiculos):
            continue
        if conf < min(0.2, CONFIDENCE_MIN[cat]):
            continue
        box = np.array(xyxy) + (x0, y0, x0, y0)
        motivo = descartar(cat, conf, box, W, H, y0 + size_h)
        if cat != "animal":   # no log: para calibrar o limiar
            print(f"{LABELS_PT[cls].lower()} {conf:.2f}"
                  f"{f' ({motivo}, ignorado)' if motivo else ''}", flush=True)
        if motivo:
            continue
        found.append({"label": LABELS_PT[cls], "category": cat,
                      "confidence": round(conf, 2),
                      "box": box.astype(int).tolist()})
    return found


def detect(frame):
    h, w = frame.shape[:2]
    found = detect_view(frame, 0, 0, w, h)
    if not DETECT_TILES:
        return found
    # Pessoa pequena, atrás de grade ou cruzando rápido some quando o frame
    # inteiro é espremido em 300x300: reanalisa recortes quadrados (metade da
    # altura) com sobreposição, que dão ao modelo a pessoa em tamanho útil.
    side = h // 2
    for y0 in (0, h - side):
        for x0 in range(0, w - side + 1, side // 2):
            found += detect_view(frame, x0, y0, side, side, veiculos=False)
    found.sort(key=lambda d: -d["confidence"])
    unique = []
    for d in found:  # a mesma pessoa aparece em vários recortes
        if not any(u["category"] == d["category"] and iou(u["box"], d["box"]) > 0.4
                   for u in unique):
            unique.append(d)
    return unique


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1])
    return inter / (area(a) + area(b) - inter or 1)


STALL_S = 10                   # sem frame novo por esse tempo -> reinicia o VLC
TRACK_GRACE_S = 60             # lembra a caixa por esse tempo se a detecção oscilar
                               # (>= STATIC_AFTER_S, senão o piscar zera o relógio)
tracked = []  # [box, first_seen, last_seen]


def drop_static(dets, now=None):
    """Descarta detecções cuja caixa está no mesmo lugar há mais de STATIC_AFTER_S.

    ponytail: um animal imóvel por >45s também some; suficiente para portão/rua.
    """
    global tracked
    now = time.time() if now is None else now
    new, keep = [], []
    for d in dets:
        hit = next((t for t in tracked if iou(t[0], d["box"]) > 0.6), None)
        since = hit[1] if hit else now
        if hit:
            tracked.remove(hit)
        new.append([d["box"], since, now])
        if now - since <= STATIC_AFTER_S:
            keep.append(d)
    tracked = new + [t for t in tracked if now - t[2] <= TRACK_GRACE_S]
    return keep


streaks = {}
visitas = {}  # categoria -> {"id", "visto", "foto"} da visita aberta
TITULOS = {"pessoa": "Pessoa detectada!", "animal": "Animal detectado!"}


def maybe_notify(dets, now=None):
    """Abre a visita quando a categoria persiste por STREAK_MIN análises
    seguidas; com ela aberta, pede uma foto a cada FOTO_VISITA_S.

    now: hora do quadro analisado (o id da visita é o nome da 1ª foto). Devolve
    os eventos sem foto (save_events anexa); "nova" = abriu a visita agora, e
    só esses mandam push."""
    now = time.time() if now is None else now
    fired = []
    by_cat = {}
    for d in dets:
        by_cat.setdefault(d["category"], []).append(d["label"])
    for cat in list(streaks):
        if cat not in by_cat:
            streaks[cat] = 0
    for cat in [c for c, v in visitas.items() if now - v["visto"] > VISITA_FIM_S]:
        del visitas[cat]                       # sumiu: a próxima é visita nova
    for cat, labels in by_cat.items():
        streaks[cat] = streaks.get(cat, 0) + 1
        if streaks[cat] < STREAK_MIN[cat]:
            continue
        v, nova = visitas.get(cat), cat not in visitas
        if nova:
            v = visitas[cat] = {"visto": now, "foto": now, "id":
                                f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}_{cat}"}
        else:
            v["visto"] = now
            if now - v["foto"] < FOTO_VISITA_S:
                continue
            v["foto"] = now
        fired.append({"title": TITULOS[cat], "cat": cat, "visita": v["id"], "nova": nova,
                      "msg": f"Câmera: {', '.join(sorted(set(labels)))} em cena."})
    return fired


# [caixa, desde, visto, vezes, avisado] de cada veículo, no lugar onde parou.
# Os da 1ª análise entram já avisados: carro estacionado quando o serviço sobe
# (ou coisa parada que o modelo chame de carro) não avisa.
parados = []
parados_inicio = [True]


def vigia_carros(carros, now=None):
    """Avisa uma vez por veículo que fica CARRO_PARADO_S no mesmo lugar (caixa
    com IoU > CARRO_IOU), visto em CARRO_VEZES análises. Carro andando vira um
    lugar novo a cada análise e não chega lá. Já avisado, só avisa de novo
    depois de CARRO_SAIU_S sem vê-lo naquele lugar."""
    global parados
    now = time.time() if now is None else now
    inicio, parados_inicio[0] = parados_inicio[0], False
    parados = [t for t in parados
               if now - t[2] <= (CARRO_SAIU_S if t[4] else CARRO_FALHA_S)]
    livres, avisar = list(parados), []
    for c in carros:
        t = max(livres, key=lambda t: iou(t[0], c["box"]), default=None)
        if t is None or iou(t[0], c["box"]) <= CARRO_IOU:
            t = [c["box"], now, now, 0, inicio]
            parados.append(t)
        else:
            livres.remove(t)
        t[2], t[3] = now, t[3] + 1
        if not t[4] and now - t[1] >= CARRO_PARADO_S and t[3] >= CARRO_VEZES:
            t[4] = True
            avisar.append(c["label"])
    if not avisar:
        return []
    msg = f"Câmera: {', '.join(sorted(set(avisar)))} parado há {CARRO_PARADO_S} s."
    return [{"title": "Carro parado!", "msg": msg, "cat": "veiculo", "nova": True}]


def kill_video(proc=None):
    """Encerra apenas o processo de vídeo iniciado pelo monitor."""
    if proc:
        proc.kill()


def vlc_frames():
    """Gera quadros pelo VLC (BGR) ou FFmpeg (I420 cru), conforme a plataforma.
    Quem precisa de BGR chama bgr()."""
    while True:
        if VIDEO_BACKEND == "vlc" and (FLATPAK_VLC or VLC_EXE):
            vlc_command = FLATPAK_VLC or [VLC_EXE]
            command = vlc_command + ["-I", "dummy", "--no-audio", "--rtsp-tcp",
                       RTSP_URL, f":sout=#transcode{{vcodec=MJPG,acodec=none,fps={VIDEO_FPS}}}"
                       ":standard{access=file,mux=mpjpeg,dst=-}"]
            use_vlc = True
        else:
            # Quadros crus (YUV4MPEG): sem codificar JPEG no FFmpeg só para o
            # Python decodificar de volta. O cabeçalho traz a resolução.
            # Hora de chegada no lugar do relógio da câmera: a da Echo pula o
            # relógio dos quadros a cada 35 min 47 s (2^31 us) e o fps=8
            # despejava ~600 quadros repetidos/s até o watchdog matar o FFmpeg
            # (~20 s de CPU e o vídeo parado a cada vez). Sem quadro B no
            # stream, a ordem não muda; medido: 8,01 quadros/s atravessando o salto.
            src = MEDIAMTX_URL if VIDEO_BACKEND == "mediamtx" else RTSP_URL
            command = [FFMPEG_EXE, "-hide_banner", "-loglevel", "error",
                       "-use_wallclock_as_timestamps", "1",
                       "-rtsp_transport", "tcp", "-i", src, "-map", "0:v:0", "-an",
                       "-vf", f"fps={VIDEO_FPS}", "-pix_fmt", "yuv420p",
                       "-f", "yuv4mpegpipe", "pipe:1"]
            use_vlc = False
        # mjpeg lê em pedaços (bufsize=0); y4m lê quadros de tamanho exato
        proc = subprocess.Popen(command, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, bufsize=0 if use_vlc else -1)
        state["video_proc"] = proc
        last = [time.time()]

        def watchdog():  # o read() do pipe bloqueia se o backend travar
            caiu = 0
            while proc.poll() is None:
                caiu = caiu + 1 if conexao_caiu(proc.pid) else 0
                if time.time() - last[0] > STALL_S or caiu >= 3:
                    saude["reinicios"].append(time.time())
                    kill_video(proc)
                    return
                time.sleep(1)
        threading.Thread(target=watchdog, daemon=True).start()
        # Drena o pipe numa thread e guarda só o quadro mais novo: se o resto
        # não der conta dos 8 fps (Pi 3 com a detecção rodando), pula quadros em
        # vez de acumular atraso no pipe — já chegou a 30 min de vídeo velho.
        newest = queue.Queue(maxsize=1)

        def reader():
            for frame in (mjpeg_frames if use_vlc else y4m_frames)(proc.stdout):
                last[0] = time.time()
                put_newest(newest, frame)
            put_newest(newest, None)
        threading.Thread(target=reader, daemon=True).start()
        try:
            while (frame := newest.get()) is not None:
                state["connected"] = True
                yield frame
        finally:
            kill_video(proc)
        state["connected"] = False
        time.sleep(2)


ATRASO_BYTES = 64 * 1024        # ~1 s de H265 do substream parado no socket


def conexao_caiu(pid):
    """O FFmpeg ficou para trás? (Linux) Atrasado, ele segue soltando vídeo velho
    por minutos e quadros continuam chegando: só o STALL_S não percebe.

    Visto no Pi: o MediaMTX desiste da conexão, mas com o buffer de recepção
    cheio o FIN nem entra, e o lado do FFmpeg segue ESTABLISHED com 94 KB
    parados. Então vale tanto socket fora de ESTABLISHED quanto fila cheia."""
    inodes = set()
    try:
        for fd in os.listdir(f"/proc/{pid}/fd"):
            try:
                alvo = os.readlink(f"/proc/{pid}/fd/{fd}")
            except OSError:
                continue
            if alvo.startswith("socket:["):
                inodes.add(alvo[8:-1])
        with open("/proc/net/tcp") as f:  # o FFmpeg está no mesmo netns
            socks = [(c[3], int(c[4].split(":")[1], 16))   # estado, rx_queue
                     for c in (l.split() for l in list(f)[1:]) if c[9] in inodes]
    except OSError:
        return False
    return bool(socks) and any(st != "01" or rx > ATRASO_BYTES  # 01 = ESTABLISHED
                               for st, rx in socks)


def mjpeg_frames(stream):
    buf = b""
    while True:
        chunk = stream.read(65536)
        if not chunk:
            return
        buf = (buf + chunk)[-4_000_000:]
        while True:
            soi = buf.find(b"\xff\xd8")
            eoi = buf.find(b"\xff\xd9", soi + 2) if soi != -1 else -1
            if eoi == -1:
                break
            jpg, buf = buf[soi:eoi + 2], buf[eoi + 2:]
            frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                yield frame


def put_newest(q, item):
    """Põe item na fila de 1 lugar, descartando o que estiver lá (um produtor só)."""
    while True:
        try:
            return q.put_nowait(item)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass


def y4m_frames(stream):
    """Quadros I420 crus (h*3/2 x w) de um fluxo YUV4MPEG2; a conversão para BGR
    fica para quem consome (bgr()), só nos quadros que alguém usa."""
    header = stream.readline()
    if not header.startswith(b"YUV4MPEG2"):
        return
    params = {p[:1]: p[1:] for p in header.split()[1:]}
    w, h = int(params[b"W"]), int(params[b"H"])
    size = w * h * 3 // 2
    while stream.readline().startswith(b"FRAME"):
        data = stream.read(size)
        if len(data) < size:
            return
        yield np.frombuffer(data, np.uint8).reshape(h * 3 // 2, w)


def bgr(frame):
    """Quadro em BGR. O do FFmpeg chega em I420 cru e só é convertido aqui,
    quando alguém usa: sem ninguém assistindo, só o quadro que vai para o
    modelo (2,5 ms por quadro 640x360 na Echo, 8 por segundo antes)."""
    if frame is None or frame.ndim == 3:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_I420)


def tamanho(frame):
    """(largura, altura) do quadro, BGR ou I420 cru (h*3/2 linhas)."""
    h, w = frame.shape[:2]
    return w, h if frame.ndim == 3 else h * 2 // 3


detect_slot = {"frame": None, "ts": 0.0, "dets": [], "dets_ts": 0.0}
detect_ready = threading.Event()


def draw_dets(frame, dets):
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        color = BOX_COLOR[d["category"]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f'{d["label"]} {int(d["confidence"]*100)}%',
                    (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2)


def save_events(fired, frame, ts, dets):
    """Foto e push com o quadro que foi analisado, não com o mais novo.

    Em CPU lenta (Echo Show: segundos por análise) o quadro do momento em que a
    análise termina já não tem a pessoa. A foto vai limpa, sem caixa nem
    porcentagem por cima; caixas, confiança e o tamanho do quadro ficam no
    eventos.jsonl (para calibrar a detecção). Push e toast só na foto que abre
    a visita, e o push não sai no modo em casa."""
    if not fired:
        return
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        return
    jpg = jpg.tobytes()
    stamp = time.localtime(ts)
    H, W = frame.shape[:2]
    push = push_ligado(ts)
    for ev in fired:
        nova = ev.pop("nova")
        ev["time"] = time.strftime("%d/%m %H:%M:%S", stamp)
        ev["photo"] = f"{time.strftime('%Y%m%d_%H%M%S', stamp)}_{ev.pop('cat')}.jpg"
        ev.setdefault("visita", ev["photo"][:-4])
        caminho = os.path.join(FOTOS_DIR, ev["photo"])
        with open(caminho, "wb") as f:
            f.write(jpg)
        if R2_ENABLED:
            r2_enfileirar("fotos", ev["photo"], caminho)
        if nova:
            desktop_notify(ev["title"], ev["msg"])
            if push:
                phone_notify(ev["title"], ev["msg"], jpg)
            else:
                ev["silencioso"] = True       # em casa: foto sem push
            if VIDEO_CLIP_S > 0:
                v_nome = iniciar_gravacao(ev["photo"][:-4] + ".mp4", ev["visita"])
                if v_nome:
                    ev["video"] = v_nome
                    ev["gravando"] = True
    with open(EVENTS_FILE, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(dict({k: v for k, v in ev.items() if k != "gravando"},
                                     dets=dets, quadro=[W, H], modelo=DETECT_MODEL),
                                ensure_ascii=False) + "\n" for ev in fired)
    with lock:
        for ev in fired:
            painel_adiciona(ev)


def _cinza_do_y():
    """Tabela Y -> cinza igual a I420 -> BGR -> BGR2GRAY do próprio OpenCV.
    No BT.601 de faixa de TV os termos de cor se cancelam no cinza (0,299 x
    1,596 = 0,587 x 0,813): o cinza só depende do Y, ~255/219 x (Y - 16)."""
    y = np.repeat(np.arange(256, dtype=np.uint8), 2)            # 2x2 por valor
    i420 = np.vstack([y, y, np.full(512, 128, np.uint8)])       # Y 2x512, U e V 1x256
    cinza = cv2.cvtColor(cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420), cv2.COLOR_BGR2GRAY)
    return np.ascontiguousarray(cinza[0, ::2])


# Miniatura do movimento direto do Y, sem converter o quadro inteiro para BGR.
# Difere do caminho por BGR em no máximo 1-2 níveis (arredondamento), contra o
# limiar de 20 do moved().
CINZA_DO_Y = _cinza_do_y()


def motion_thumb(frame):
    if frame.ndim == 2:   # I420 cru: o cinza sai do Y (as primeiras 2/3 das linhas)
        # Fora de 16-235 o cinza satura (grade preta, céu): limita antes de
        # tirar a média, e a tabela vai só na miniatura. Na Echo: 0,9 ms, contra
        # 1,8 ms com a tabela no quadro inteiro e 2,5 + 1,2 ms por BGR.
        y = cv2.min(cv2.max(frame[:frame.shape[0] * 2 // 3], 16), 235)
        small = cv2.LUT(cv2.resize(y, (160, 90), interpolation=cv2.INTER_AREA), CINZA_DO_Y)
    else:
        small = cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(small, (5, 5), 0)


def moved(ref, thumb):
    """Algo do tamanho de gente mudou desde a última análise? Diferença acima de
    20 (ruído de compressão fica abaixo), sem os pontos soltos (abertura 3x3,
    tira chuva) e com a maior mancha >= MOTION_BLOB."""
    if ref is None or MOTION_BLOB <= 0:
        return True
    mudou = (cv2.absdiff(ref, thumb) > 20).astype(np.uint8)
    mudou = cv2.morphologyEx(mudou, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mudou, connectivity=8)
    return n > 1 and stats[1:, cv2.CC_STAT_AREA].max() >= MOTION_BLOB


def detect_loop():
    # Prioridade baixa só nesta thread (Linux): se a CPU não der para tudo, quem
    # atrasa é a detecção, não o FFmpeg — senão ele fica para trás no H265 e o
    # MediaMTX derruba a sessão (vídeo congelado). Com DETECT_THREADS=1 o
    # MobileNet roda inteiro aqui; com mais, os workers do TBB ficam em nice 0.
    if hasattr(os, "setpriority"):
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), DETECT_NICE)
    ref, last_run = None, 0.0
    while True:
        detect_ready.wait()
        detect_ready.clear()
        with lock:
            frame, ts = detect_slot["frame"], detect_slot["ts"]
        thumb = motion_thumb(frame)
        if not moved(ref, thumb) and time.time() - last_run < MOTION_IDLE_S:
            continue  # cena parada: não gasta o MobileNet
        ref, last_run = thumb, time.time()
        frame = bgr(frame)
        todas = detect(frame)
        # Veículo segue outro caminho: parado é justamente o que interessa (o
        # drop_static o descartaria).
        carros = [d for d in todas if d["category"] == "veiculo"]
        dets = drop_static([d for d in todas if d["category"] != "veiculo"])
        fired = maybe_notify(dets, ts)  # sempre, para zerar streaks quando a cena esvazia
        fired += vigia_carros(carros, ts)
        dets += carros
        with lock:
            detect_slot["dets"], detect_slot["dets_ts"] = dets, ts
        save_events(fired, frame, ts, dets)
        time.sleep(DETECT_INTERVAL_S)


# ------------------------------------------------------------ saúde do vídeo
# Push no celular quando o vídeo para (câmera fora da rede, FFmpeg travado) e
# quando volta; e se o watchdog reinicia o FFmpeg demais (Pi sem CPU).
SEM_VIDEO_S = 60
saude = {"ultimo_quadro": time.time(), "sem_video": False,
         "reinicios": deque(maxlen=20), "aviso_reinicio": 0.0}


def checar_saude(agora):
    """Pushes devidos agora: um por mudança de estado, não um por checagem."""
    msgs = []
    parado = agora - saude["ultimo_quadro"] > SEM_VIDEO_S
    if parado != saude["sem_video"]:
        saude["sem_video"] = parado
        desde = time.strftime("%H:%M", time.localtime(saude["ultimo_quadro"]))
        msgs.append(("Câmera sem imagem", f"Nenhum quadro novo desde {desde}.") if parado
                    else ("Câmera voltou", "O vídeo voltou ao normal."))
    recentes = sum(agora - t < 600 for t in saude["reinicios"])
    if recentes >= 3 and agora - saude["aviso_reinicio"] > 3600:
        saude["aviso_reinicio"] = agora
        msgs.append(("Vídeo instável", f"O FFmpeg foi reiniciado {recentes} vezes em "
                                       "10 min: o Pi pode estar sem CPU."))
    return msgs


def heartbeat_devido(agora):
    """Hora de pingar o HEARTBEAT_URL? Só com vídeo chegando: Echo desligada,
    sem rede, app travado ou câmera fora do ar param os pings do mesmo jeito."""
    if not HEARTBEAT_URL or saude["sem_video"]:
        return False
    if agora - saude.get("ultimo_ping", 0.0) < HEARTBEAT_S:
        return False
    saude["ultimo_ping"] = agora
    return True


def pingar():
    try:
        urllib.request.urlopen(HEARTBEAT_URL, timeout=15).close()
    except OSError as e:
        print(f"heartbeat falhou: {e}", flush=True)


def saude_loop():
    while True:
        time.sleep(10)
        agora = time.time()
        for titulo, msg in checar_saude(agora):
            print(f"saúde: {titulo} - {msg}", flush=True)
            phone_notify(titulo, msg)
        if heartbeat_devido(agora):
            threading.Thread(target=pingar, daemon=True).start()


def capture_loop():
    for frame in vlc_frames():
        agora = time.time()
        saude["ultimo_quadro"] = agora
        with lock:
            frame_times.append(agora)
            detect_slot["frame"] = frame   # ninguém escreve nele: o desenho vai numa cópia
            detect_slot["ts"] = agora
            dets = detect_slot["dets"]
        detect_ready.set()
        if not state["espectadores"]:
            with lock:
                state["detections"] = dets
            continue  # ninguém vendo: sem BGR, desenho nem JPEG (a foto do alerta sai do detect_loop)
        tela = bgr(frame)
        if tela is frame:                  # o VLC já entrega BGR: o desenho não vaza pro detector
            tela = frame.copy()
        draw_dets(tela, dets)
        ok, jpg = cv2.imencode(".jpg", tela, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with lock:
                state["jpeg"] = jpg.tobytes()
                state["detections"] = dets


# ------------------------------------------------------------ áudio
# O VLC não extrai o áudio dessa câmera e, pior, ocupa a única sessão de
# áudio que ela aceita. Então o áudio vem por um cliente RTSP próprio, via
# TCP intercalado (atravessa o NAT do WSL), e vai pro navegador como PCM16.
def _alaw_table():
    t = np.empty(256, np.int16)
    for i in range(256):
        a = i ^ 0x55
        v = (a & 0x0F) << 4
        seg = (a & 0x70) >> 4
        v = v + 8 if seg == 0 else (v + 0x108) << max(seg - 1, 0)
        t[i] = v if a & 0x80 else -v
    return t
ALAW = _alaw_table()
audio_clients = set()          # queue.Queue por cliente de /audio
audio_ready = threading.Event()
audio_thread_started = False
audio_thread_lock = threading.Lock()


def rtsp_audio():
    """Gera payloads PCMA (A-law) do track de áudio, reconectando sempre."""
    relay_audio = os.environ.get("AUDIO_RTSP_URL")
    url = relay_audio or RTSP_URL
    parsed = urlsplit(url)
    host, port = parsed.hostname, parsed.port or 554
    user = unquote(parsed.username or "")
    pwd = unquote(parsed.password or "")
    while True:
        s = None
        try:
            s = socket.create_connection((host, int(port)), timeout=5)
            cseq, auth, pend = [0], {}, [b""]

            def rx():  # recv() devolve b"" quando o outro lado fecha: sem isso o laço gira a 100% de CPU
                d = s.recv(65536)
                if not d:
                    raise OSError("RTSP: conexão fechada")
                return d

            def req(method, target, extra=""):
                cseq[0] += 1
                hdr = ""
                if auth:
                    ha1 = hashlib.md5(f"{user}:{auth['realm']}:{pwd}".encode()).hexdigest()
                    ha2 = hashlib.md5(f"{method}:{url}".encode()).hexdigest()
                    resp = hashlib.md5(f"{ha1}:{auth['nonce']}:{ha2}".encode()).hexdigest()
                    hdr = (f'Authorization: Digest username="{user}", realm="{auth["realm"]}", '
                           f'nonce="{auth["nonce"]}", uri="{url}", response="{resp}"\r\n')
                s.sendall(f"{method} {target} RTSP/1.0\r\nCSeq: {cseq[0]}\r\n{hdr}{extra}\r\n".encode())
                buf = pend[0]
                while True:  # pacotes $ intercalados podem vir antes da resposta
                    while len(buf) >= 4 and buf[0] == 0x24:
                        n = int.from_bytes(buf[2:4], "big")
                        if len(buf) < 4 + n:
                            break
                        buf = buf[4 + n:]
                    if buf.startswith(b"RTSP") and b"\r\n\r\n" in buf:
                        break
                    buf += rx()
                head, _, rest = buf.partition(b"\r\n\r\n")
                head = head.decode(errors="replace")
                m = re.search(r"Content-Length: (\d+)", head)
                n = int(m.group(1)) if m else 0
                while len(rest) < n:
                    rest += rx()
                pend[0] = rest[n:]
                return head

            h = req("DESCRIBE", url, "Accept: application/sdp\r\n")
            if " 401 " in h:
                auth = dict(re.findall(r'(realm|nonce)="([^"]+)"', h))
                h = req("DESCRIBE", url, "Accept: application/sdp\r\n")
            # A câmera usa track1/track2; o relay MediaMTX usa trackID=0/trackID=1.
            video_track = "/trackID=0" if relay_audio else "/track1"
            audio_track = "/trackID=1" if relay_audio else "/track2"
            h = req("SETUP", url + video_track,
                    "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n")
            sess = re.search(r"Session: ([^;\r\n]+)", h).group(1)
            h = req("SETUP", url + audio_track,
                    f"Transport: RTP/AVP/TCP;unicast;interleaved=2-3\r\nSession: {sess}\r\n")
            if " 200 " not in h.splitlines()[0]:
                proc = state.get("video_proc")   # VLC pegou a vaga de áudio: derruba, ele reinicia sem ela
                if proc and not relay_audio:     # no relay a falha é stream sem áudio (onvif2): não derruba o vídeo
                    kill_video(proc)
                raise OSError("SETUP áudio: " + h.splitlines()[0])
            req("PLAY", url, f"Session: {sess}\r\nRange: npt=0.000-\r\n")
            audio_ready.set()
            s.settimeout(STALL_S)
            buf, keep = pend[0], time.time()
            while True:
                if time.time() - keep > 30:  # sessão expira em 60 s sem requisição
                    keep = time.time()
                    s.sendall(f"OPTIONS {url} RTSP/1.0\r\nCSeq: 99\r\nSession: {sess}\r\n\r\n".encode())
                buf += rx()
                while True:
                    if buf.startswith(b"RTSP"):       # resposta do OPTIONS no meio do fluxo
                        i = buf.find(b"\r\n\r\n")
                        if i == -1:
                            break
                        buf = buf[i + 4:]
                        continue
                    if len(buf) < 4:
                        break
                    if buf[0] != 0x24:
                        buf = buf[1:]
                        continue
                    ch, n = buf[1], int.from_bytes(buf[2:4], "big")
                    if len(buf) < 4 + n:
                        break
                    pkt, buf = buf[4:4 + n], buf[4 + n:]
                    if ch == 2 and len(pkt) > 12:      # canal 2 = áudio; tira o cabeçalho RTP
                        hl = 12 + 4 * (pkt[0] & 0x0F)
                        if pkt[0] & 0x10:              # extensão
                            hl += 4 + 4 * int.from_bytes(pkt[hl + 2:hl + 4], "big")
                        yield pkt[hl:]
        except (OSError, AttributeError, IndexError):
            audio_ready.clear()
            time.sleep(3)
        finally:
            if s:
                s.close()


def audio_loop():
    for alaw in rtsp_audio():
        pcm = ALAW[np.frombuffer(alaw, np.uint8)].tobytes()
        for q in list(audio_clients):
            if q.qsize() < 200:            # cliente lento: descarta em vez de acumular atraso
                q.put(pcm)


@app.route("/audio")
def audio():
    """PCM16 LE mono, AUDIO_RATE Hz, sem cabeçalho; o navegador toca via Web Audio."""
    global audio_thread_started
    with audio_thread_lock:
        if not audio_thread_started:
            threading.Thread(target=audio_loop, daemon=True).start()
            audio_thread_started = True
    q = queue.Queue()
    audio_clients.add(q)

    def gen():
        try:
            while True:
                try:
                    yield q.get(timeout=1)
                except queue.Empty:  # sem áudio, manda silêncio: só escrevendo se percebe que o cliente saiu
                    yield bytes(AUDIO_RATE // 25)  # 20 ms de PCM16
        finally:
            audio_clients.discard(q)
    return Response(gen(), mimetype="application/octet-stream")


@app.route("/stream")
def stream():
    def gen():  # só quadro novo: repetir o mesmo JPEG pesava no cloudflared do Pi
        enviado = None
        with lock:
            state["espectadores"] += 1
        try:
            while True:
                with lock:
                    jpg = state["jpeg"]
                if jpg and jpg is not enviado:
                    enviado = jpg
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                           + jpg + b"\r\n")
                time.sleep(0.05)
        finally:  # cliente fechou: o servidor de WSGI fecha o gerador
            with lock:
                state["espectadores"] -= 1
    return Response(gen(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


HD_ARQ = re.compile(r"[\w-]+(\.[\w]+)?")   # index.m3u8, *.mp4: sem / nem ..


@app.route("/hd/<arq>")
def hd(arq):
    """Repassa o HLS do MediaMTX (só no loopback do container) com o login do
    painel. O MediaMTX puxa o stream principal da câmera só enquanto alguém
    assiste, e fecha um minuto depois do último pedido."""
    if not HLS_URL or not HD_ARQ.fullmatch(arq):
        return "sem HD", 404
    url = f"{HLS_URL}/{arq}"
    if request.query_string:          # _HLS_msn/_HLS_part do LL-HLS
        url += "?" + request.query_string.decode()
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            corpo, tipo = r.read(), r.headers.get("Content-Type")
    except urllib.error.HTTPError as e:
        return Response(e.read(), e.code)
    except OSError:
        return "HD indisponível", 502
    return Response(corpo, content_type=tipo, headers={"Cache-Control": "no-store"})


@app.route("/fotos/<path:name>")
def foto(name):
    local = os.path.join(FOTOS_DIR, name)
    if "/" not in name and "\\" not in name and os.path.isfile(local):
        return send_from_directory(FOTOS_DIR, name)
    if R2_ENABLED and FOTO_RE.fullmatch(name):
        resp = redirect(r2_presign(f"fotos/{name}"), code=302)
        resp.headers["Cache-Control"] = "private, max-age=300"
        return resp
    return send_from_directory(FOTOS_DIR, name)


@app.route("/videos/<name>")
def video(name):
    if not VIDEO_RE.fullmatch(name):
        return "vídeo inválido", 400
    local = os.path.join(VIDEOS_DIR, name)
    if os.path.isfile(local):
        return send_from_directory(VIDEOS_DIR, name, mimetype="video/mp4", conditional=True)
    if R2_ENABLED:
        resp = redirect(r2_presign(f"videos/{name}"), code=302)
        resp.headers["Cache-Control"] = "private, max-age=300"
        return resp
    return "vídeo não encontrado", 404


ROTULOS_JSON = os.path.join(FOTOS_DIR, "rotulos.json")  # foto -> "real" | "falso"
rotulos_lock = threading.Lock()


def ler_rotulos(arquivo=None):
    try:
        with open(arquivo or ROTULOS_JSON, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def historico(fotos_nomes=None, videos_map=None):
    """Todas as fotos de alerta, com a visita de cada uma: visitas da mais nova
    para a mais antiga, e as fotos de cada visita em ordem de hora. A fonte é a
    lista de arquivos (local + R2), não o eventos.jsonl: ele não tem as fotos
    antigas, nem a visita das de antes de 2026-11-09. Essas juntam pela hora,
    com a regra de hoje: mesma categoria, sem buraco maior que VISITA_FIM_S."""
    eventos = ler_eventos() or []
    visita_de = {ev["photo"]: ev["visita"] for ev in eventos
                 if ev.get("visita") and ev.get("photo")}
    video_de = {ev["visita"]: ev["video"] for ev in eventos
                if ev.get("visita") and ev.get("video")}
    rotulos = ler_rotulos()
    vids = todos_videos() if videos_map is None else videos_map
    nomes = todas_fotos() if fotos_nomes is None else sorted(fotos_nomes)
    itens, ultima, inicio = [], {}, {}
    for nome in nomes:
        m = FOTO_RE.fullmatch(nome)
        if not m:
            continue
        d, h, cat = m.groups()
        v = visita_de.get(nome)
        if v is None:
            t = time.mktime(time.strptime(d + h, "%Y%m%d%H%M%S"))
            ant = ultima.get(cat)
            v = ant[1] if ant and t - ant[0] <= VISITA_FIM_S else nome[:-4]
            ultima[cat] = (t, v)
        inicio.setdefault(v, nome)
        vid = video_de.get(v)
        if vid not in vids:
            cand = f"{v}.mp4"
            vid = cand if cand in vids else (f"{nome[:-4]}.mp4" if f"{nome[:-4]}.mp4" in vids else None)
        itens.append({"photo": nome, "dia": f"{d[:4]}-{d[4:6]}-{d[6:]}",
                      "hora": f"{h[:2]}:{h[2:4]}:{h[4:]}", "cat": cat,
                      "visita": v, "rotulo": rotulos.get(nome), "video": vid})
    itens.sort(key=lambda i: inicio[i["visita"]], reverse=True)  # estável
    return itens


def videos_lista(fotos_nomes=None, videos_map=None):
    """Clipes de vídeo gravados (local + R2), do mais novo ao mais antigo."""
    vids = todos_videos() if videos_map is None else videos_map
    fotos = set(todas_fotos() if fotos_nomes is None else fotos_nomes)
    itens = []
    for nome in sorted(vids, reverse=True):
        m = VIDEO_RE.fullmatch(nome)
        if not m:
            continue
        d, h, cat = m.groups()
        base = nome[:-4]
        foto_par = f"{base}.jpg" if f"{base}.jpg" in fotos else None
        itens.append({"video": nome, "dia": f"{d[:4]}-{d[4:6]}-{d[6:]}",
                      "hora": f"{h[:2]}:{h[2:4]}:{h[4:]}", "cat": cat,
                      "visita": base, "photo": foto_par, "tamanho": vids[nome]})
    return itens


@app.route("/historico")
@app.route("/videos")
def historico_page():
    return HISTORICO


@app.route("/historico.json")
def historico_json():
    return jsonify(historico())


@app.route("/videos.json")
def videos_json():
    return jsonify(videos_lista())


@app.route("/rotulos", methods=["POST"])
def rotular():
    """Marca fotos como alerta certo ("real") ou falso alarme ("falso"); None
    apaga. O test_detect.py usa isso para conferir os filtros e o modelo."""
    d = request.get_json(silent=True) or {}
    fotos, rotulo = d.get("fotos"), d.get("rotulo")
    if (rotulo not in ("real", "falso", None) or not isinstance(fotos, list)
            or not all(isinstance(f, str) and FOTO_RE.fullmatch(f) for f in fotos)):
        return "pedido inválido", 400
    with rotulos_lock:
        rotulos = ler_rotulos()
        for f in fotos:
            if rotulo:
                rotulos[f] = rotulo
            else:
                rotulos.pop(f, None)
        with open(ROTULOS_JSON + ".tmp", "w", encoding="utf-8") as f:
            json.dump(rotulos, f, indent=0, sort_keys=True)
        os.replace(ROTULOS_JSON + ".tmp", ROTULOS_JSON)
    return "ok"


@app.route("/modo", methods=["GET", "POST"])
def modo_http():
    if request.method == "POST":
        novo = modo_valido(request.get_json(silent=True))
        if novo is None:
            return "modo inválido", 400
        modo.update(novo)
        with open(MODO_JSON + ".tmp", "w", encoding="utf-8") as f:
            json.dump(modo, f)
        os.replace(MODO_JSON + ".tmp", MODO_JSON)
    return jsonify(dict(modo, push=push_ligado()))


def _fps_real(agora=None):
    """Taxa real de quadros recebidos na janela recente (0.0 se parada)."""
    agora = time.time() if agora is None else agora
    if len(frame_times) < 2 or agora - frame_times[-1] > 3.0:
        return 0.0
    dt = frame_times[-1] - frame_times[0]
    return round((len(frame_times) - 1) / dt, 1) if dt > 0.05 else 0.0


@app.route("/status")
def status():
    agora = time.time()
    with lock:
        frame = detect_slot["frame"]
        fps = _fps_real(agora)
        return jsonify(connected=state["connected"],
                       detections=state["detections"],
                       # para o modo HD desenhar as caixas no instante certo
                       det_ts=detect_slot["dets_ts"],
                       quadro=tamanho(frame) if frame is not None else None,
                       events=list(state["events"]),
                       push=push_ligado(), hd=bool(HLS_URL),
                       r2=R2_ENABLED, gravando=_gravacao_ativa["nome"] is not None,
                       fps=fps, fps_cfg=VIDEO_FPS,
                       frame_age_s=round(max(0.0, agora - saude["ultimo_quadro"]), 1) if state["connected"] else None,
                       model="YOLOX" if YOLOX else "MobileNet",
                       uptime_s=int(max(0.0, agora - START_TIME)),
                       viewers=state["espectadores"],
                       server_time=time.strftime("%H:%M:%S"))


@app.route("/test")
def test():
    """Simula uma notificação (testa bipe/PiP/toast sem a câmera)."""
    fotos = todas_fotos()
    ev = {"time": time.strftime("%H:%M:%S"), "title": "Teste!",
          "msg": "Notificação simulada.", "photo": fotos[-1] if fotos else None}
    desktop_notify("Teste", ev["msg"])
    with lock:
        jpg = state["jpeg"]
        state["events"].appendleft(ev)
    if jpg is None and ev["photo"]:
        local = os.path.join(FOTOS_DIR, ev["photo"])
        if os.path.isfile(local):
            with open(local, "rb") as f:
                jpg = f.read()
        elif R2_ENABLED:
            try:
                _, jpg = r2_request("GET", f"fotos/{ev['photo']}", timeout=15)
            except OSError:
                jpg = None
    phone_notify("Teste", ev["msg"], jpg)
    return "ok, notificação simulada"


# ------------------------------------------------------------ PTZ e posições
# A câmera não informa onde está, e o passo é irregular (direita anda mais que
# esquerda). Então a posição é contada em px da miniatura 320x180 com o passo
# médio de cada direção, e cada posição salva guarda também a miniatura: ao
# voltar, anda pela conta e acerta o resto comparando a imagem (phaseCorrelate).
PRESETS_DIR = os.path.join(FOTOS_DIR, ".presets")  # oculto: fora do /test
PRESETS_JSON = os.path.join(PRESETS_DIR, "presets.json")
PASSO_PX = {"direita": 25, "esquerda": 15, "cima": 15, "baixo": 15}  # medido no Pi
VIDEO_ATRASO_S = 2.5           # o quadro que chega reflete o passo ~2s depois
ptz_lock = threading.Lock()
ptz_state = {"pos": [0.0, 0.0], "presets": {}, "indo": None}
try:
    with open(PRESETS_JSON) as f:
        ptz_state.update(json.load(f))
except (OSError, ValueError):
    pass


def ptz_salvar():
    os.makedirs(PRESETS_DIR, exist_ok=True)
    with open(PRESETS_JSON + ".tmp", "w") as f:
        json.dump({"pos": ptz_state["pos"], "presets": ptz_state["presets"]}, f)
    os.replace(PRESETS_JSON + ".tmp", PRESETS_JSON)


def ptz_passo(direcao):
    with ptz_lock:
        ptz.mover(direcao)
        x, y = ptz.VELOCIDADE[direcao]
        ptz_state["pos"][0] += x * PASSO_PX[direcao]
        ptz_state["pos"][1] += y * PASSO_PX[direcao]
        ptz_salvar()


def miniatura(frame):
    return cv2.cvtColor(cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY).astype(np.float32)


def falta_andar(ref, atual):
    """(x, y, confiança): quanto a câmera precisa andar, em px da miniatura
    (+x = direita, +y = cima), para a imagem atual virar a de referência."""
    (dx, dy), conf = cv2.phaseCorrelate(ref, atual)
    return dx, -dy, conf


def rumo(ex, ey):
    """Direção do próximo passo, ou None se já está a menos de meio passo."""
    if abs(ex) > PASSO_PX["esquerda"] / 2:
        return "direita" if ex > 0 else "esquerda"
    if abs(ey) > PASSO_PX["cima"] / 2:
        return "cima" if ey > 0 else "baixo"
    return None


def ptz_ir(nome):
    alvo = ptz_state["presets"][nome]
    eu = object()
    ptz_state["indo"] = eu     # um movimento manual (ou outra ida) cancela esta
    for _ in range(80):        # grosso: pela posição contada
        pos = ptz_state["pos"]
        d = rumo(alvo["pos"][0] - pos[0], alvo["pos"][1] - pos[1])
        if d is None or ptz_state["indo"] is not eu:
            break
        ptz_passo(d)
    ref = cv2.imread(os.path.join(PRESETS_DIR, alvo["img"]), cv2.IMREAD_GRAYSCALE)
    for _ in range(10):        # fino: pela imagem salva
        time.sleep(VIDEO_ATRASO_S)
        with lock:
            frame = detect_slot["frame"]
        if ref is None or frame is None or ptz_state["indo"] is not eu:
            break
        ex, ey, conf = falta_andar(ref.astype(np.float32), miniatura(bgr(frame)))
        if conf < 0.05:        # cena mudou demais (noite, chuva): fica na conta
            break
        ptz_state["pos"] = [alvo["pos"][0] - ex, alvo["pos"][1] - ey]  # recalibra
        d = rumo(ex, ey)
        if d is None:
            break
        ptz_passo(d)
    if ptz_state["indo"] is eu:
        ptz_state["indo"] = None


@app.route("/ptz/<direcao>", methods=["POST"])
def ptz_http(direcao):
    if direcao not in ptz.VELOCIDADE:
        return "direção inválida", 400
    ptz_state["indo"] = None
    ptz_passo(direcao)
    return "ok"


NOME_POSICAO = re.compile(r"[\w ,.-]{1,30}")  # vira texto de botão: sem < > & "


@app.route("/posicoes")
def posicoes():
    return jsonify(sorted(ptz_state["presets"]))


@app.route("/posicoes/<nome>", methods=["PUT", "POST", "DELETE"])
def posicao(nome):
    nome = nome.strip()
    if not NOME_POSICAO.fullmatch(nome):
        return "nome inválido", 400
    if request.method == "DELETE":
        alvo = ptz_state["presets"].pop(nome, None)
        if alvo:
            try:
                os.remove(os.path.join(PRESETS_DIR, alvo["img"]))
            except OSError:
                pass
            ptz_salvar()
        return "ok"
    if request.method == "POST":  # ir
        if nome not in ptz_state["presets"]:
            return "posição não existe", 404
        threading.Thread(target=ptz_ir, args=(nome,), daemon=True).start()
        return "ok"
    with lock:                    # PUT: salvar a posição atual
        frame = detect_slot["frame"]
    if frame is None:
        return "sem vídeo", 503
    img = hashlib.sha1(nome.encode()).hexdigest()[:12] + ".png"
    os.makedirs(PRESETS_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(PRESETS_DIR, img), miniatura(bgr(frame)).astype(np.uint8))
    ptz_state["presets"][nome] = {"pos": list(ptz_state["pos"]), "img": img}
    ptz_salvar()
    return "ok"


@app.route("/")
def index():
    return PAGE


# Icone da aba: camera hardware escura com lente azul e LED verde de status.
# Fica no codigo para nao mudar o COPY dos Dockerfiles.
FAVICON = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<rect width="64" height="64" rx="14" fill="#09090b"/>
<rect x="2" y="2" width="60" height="60" rx="12" fill="none" stroke="#27272a" stroke-width="2"/>
<path d="M23 17h18l4 6h7a4 4 0 0 1 4 4v20a4 4 0 0 1-4 4H12a4 4 0 0 1-4-4V27a4 4 0 0 1 4-4h7z" fill="#e4e4e7"/>
<circle cx="32" cy="37" r="11" fill="#09090b"/>
<circle cx="32" cy="37" r="6" fill="#2563eb"/>
<circle cx="49" cy="29" r="3" fill="#22c55e"/>
</svg>"""


# /favicon.ico: navegador que nao le o <link> pede esse caminho por conta propria.
@app.route("/favicon.svg")
@app.route("/favicon.ico")
def favicon():
    return Response(FAVICON, mimetype="image/svg+xml",
                    headers={"Cache-Control": "public, max-age=86400"})


PAGE = """<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Camera Monitor</title>
<link rel="icon" type="image/svg+xml" href="/favicon.svg"><style>
  :root{
    --bg-app:#09090b;--bg-surface:#111113;--bg-elevated:#18181b;--bg-hover:#222226;
    --border:#222226;--border-strong:#323238;
    --text:#f4f4f5;--text-2:#a1a1aa;--text-3:#71717a;
    --accent:#2563eb;--accent-hover:#1d4ed8;--accent-soft:rgba(37,99,235,.16);
    --live:#22c55e;--danger:#ef4444;--warn:#f59e0b;
    --cat-pessoa:#f59e0b;--cat-animal:#22c55e;--cat-veiculo:#38bdf8;
    --font-sans:ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
    --font-mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace;
  }
  *,*::before,*::after{box-sizing:border-box}
  html,body{height:100%}
  body{margin:0;font:13px/1.45 var(--font-sans);background:var(--bg-app);color:var(--text);
       -webkit-font-smoothing:antialiased;color-scheme:dark}
  button,select,input{font:inherit;color:inherit}
  :focus-visible{outline:2px solid var(--accent);outline-offset:1px}
  *{scrollbar-width:thin;scrollbar-color:#27272a transparent}
  svg.ic{width:15px;height:15px;display:block;flex:none;stroke:currentColor;fill:none;
         stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}

  /* Header */
  header{min-height:48px;padding:6px 14px;background:var(--bg-surface);
         border-bottom:1px solid var(--border);display:flex;flex-wrap:wrap;
         gap:10px;align-items:center}
  .brand{display:flex;align-items:center;gap:8px;min-width:0}
  .brand-ic{width:24px;height:24px;border-radius:5px;background:var(--bg-elevated);
            border:1px solid var(--border-strong);display:grid;place-items:center;
            color:var(--text);flex:none}
  h1{font-size:14px;font-weight:600;letter-spacing:-.01em;margin:0;white-space:nowrap}
  .local-tag{font:500 11px/1 var(--font-mono);color:var(--text-2);background:var(--bg-elevated);
             border:1px solid var(--border);border-radius:4px;padding:3px 6px;white-space:nowrap}
  .nav-tabs{display:inline-flex;align-items:center;gap:2px;background:var(--bg-app);
            border:1px solid var(--border);border-radius:6px;padding:2px}
  .nav-tab{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:4px;
           color:var(--text-2);text-decoration:none;font-size:12px;font-weight:500;
           transition:background .12s,color .12s;white-space:nowrap}
  .nav-tab:hover{color:var(--text);background:var(--bg-elevated)}
  .nav-tab.on{background:var(--bg-elevated);color:var(--text);
              box-shadow:inset 0 0 0 1px var(--border-strong)}

  .hdr-right{margin-left:auto;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
  #modobox{display:inline-flex;flex-wrap:wrap;gap:6px;align-items:center;
           background:var(--bg-elevated);border:1px solid var(--border);
           border-radius:6px;padding:3px 8px;min-height:30px}
  .push-dot{width:7px;height:7px;border-radius:50%;background:var(--live);flex:none}
  .push-dot.off{background:var(--warn)}
  #modobox select,#modobox input{background:transparent;color:var(--text);border:0;
                                 padding:2px 4px;font-size:12px;cursor:pointer}
  #modobox select option{background:var(--bg-elevated);color:var(--text)}
  #horario{display:inline-flex;align-items:center;gap:4px;color:var(--text-2);
           font:12px var(--font-mono);font-variant-numeric:tabular-nums;
           border-left:1px solid var(--border-strong);padding-left:6px}
  #horario[hidden]{display:none}
  #horario input{background:var(--bg-app);border:1px solid var(--border);border-radius:4px;
                 padding:2px 4px;font:12px var(--font-mono)}
  #push{font:600 10px/1 var(--font-mono);text-transform:uppercase;letter-spacing:.04em;
        padding:3px 6px;border-radius:4px;background:rgba(34,197,94,.14);color:#86efac;
        border:1px solid rgba(34,197,94,.28)}
  #push.off{background:rgba(245,158,11,.14);color:#fcd34d;border-color:rgba(245,158,11,.28)}
  #push[hidden]{display:none}

  .btn{display:inline-flex;align-items:center;justify-content:center;gap:6px;height:30px;
       padding:0 10px;border-radius:5px;border:1px solid var(--border-strong);
       background:var(--bg-elevated);color:var(--text);font-size:12px;font-weight:500;
       cursor:pointer;transition:background .12s,border-color .12s,color .12s;white-space:nowrap}
  .btn:hover{background:var(--bg-hover);border-color:#44444c}
  .btn:disabled{opacity:.38;cursor:not-allowed}
  .btn.on{background:var(--accent);border-color:var(--accent);color:#fff}
  .btn.on:hover{background:var(--accent-hover);border-color:var(--accent-hover)}
  .btn.ok{border-color:rgba(34,197,94,.55);color:#86efac}
  .btn-icon{width:30px;padding:0}
  .btn-auto{padding:0 8px;gap:4px;font:600 11px var(--font-mono);font-variant-numeric:tabular-nums}

  /* Main NVR Split Workspace */
  main{display:grid;grid-template-columns:minmax(0,1fr) 320px;height:calc(100vh - 48px);
       min-height:360px;overflow:hidden}
  @media(min-width:1200px){main{grid-template-columns:minmax(0,1fr) 360px}}
  @media(min-width:1440px){main{grid-template-columns:minmax(0,1fr) 396px}}
  body.focus-mode main{grid-template-columns:minmax(0,1fr)}
  body.focus-mode .lista{display:none}

  /* Live Camera Panel (moves intact into Document PiP) */
  #painel{display:flex;flex-direction:column;min-width:0;min-height:0;background:var(--bg-app);
          position:relative;transition:box-shadow .18s}
  #painel.alerting{box-shadow:inset 0 0 0 2px var(--danger)}
  .barra{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:7px 12px;
         background:var(--bg-surface);border-bottom:1px solid var(--border);flex:none}
  .barra-left{display:flex;align-items:center;gap:8px;min-width:0;flex-wrap:wrap}
  .barra-right{margin-left:auto;display:flex;align-items:center;gap:5px;flex-wrap:wrap}
  .sep{width:1px;height:18px;background:var(--border-strong);margin:0 2px}

  #st-pill{display:inline-flex;align-items:center;gap:6px;padding:3px 8px;border-radius:4px;
           border:1px solid rgba(239,68,68,.35);background:rgba(239,68,68,.12);
           font:600 11px/1 var(--font-mono);letter-spacing:.04em;color:#fca5a5}
  #st-pill.on{border-color:rgba(34,197,94,.35);background:rgba(34,197,94,.12);color:#86efac}
  #st-pill.warn{border-color:rgba(245,158,11,.35);background:rgba(245,158,11,.12);color:#fcd34d}
  #st{width:7px;height:7px;border-radius:50%;background:var(--danger);flex:none}
  #st-pill.on #st{background:var(--live)}
  #st-pill.warn #st{background:var(--warn)}

  #rec-badge{display:inline-flex;align-items:center;gap:5px;padding:3px 7px;border-radius:4px;
             background:rgba(239,68,68,.18);border:1px solid rgba(239,68,68,.45);
             color:#fecaca;font:600 11px/1 var(--font-mono);letter-spacing:.04em}
  #rec-badge[hidden]{display:none}
  .rec-dot{width:6px;height:6px;border-radius:50%;background:var(--danger);
           animation:pulse 1.1s ease-in-out infinite}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.25}}

  #meta{display:flex;align-items:center;gap:6px;font:11px/1 var(--font-mono);
        font-variant-numeric:tabular-nums;color:var(--text-2);white-space:nowrap}
  #meta .mchip{padding:3px 6px;border-radius:4px;background:var(--bg-elevated);
               border:1px solid var(--border);color:var(--text-2)}
  #meta .mchip.r2{color:#93c5fd;border-color:rgba(59,130,246,.3);background:rgba(37,99,235,.1)}
  #hd{font:600 11px var(--font-mono);letter-spacing:.04em;padding:0 9px}

  /* Video Stage */
  .cam{position:relative;flex:1;min-height:0;background:#000;overflow:hidden;
       display:flex;align-items:center;justify-content:center;user-select:none}
  .cam img,.cam video{width:100%;height:100%;object-fit:contain;display:block;background:#000}
  .cam canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
  .cam [hidden]{display:none}
  #offline{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;
           justify-content:center;gap:8px;background:rgba(9,9,11,.82);color:var(--text-2);
           font:12px var(--font-mono);pointer-events:none;text-align:center;padding:16px}
  #offline[hidden]{display:none}
  #offline strong{color:var(--text);font-size:13px;font-weight:600}

  /* Subtle Hardware PTZ Edge Controls */
  .seta{position:absolute;display:grid;place-items:center;border:1px solid rgba(255,255,255,.14);
        background:rgba(17,17,19,.72);color:var(--text);border-radius:5px;cursor:pointer;
        opacity:.26;transition:opacity .15s,background .12s,border-color .12s;
        touch-action:none;user-select:none;-webkit-user-select:none;z-index:2}
  .cam:hover .seta,.seta:focus-visible{opacity:.92}
  .seta:hover{background:rgba(24,24,27,.94);border-color:rgba(255,255,255,.32)}
  .seta:active{background:var(--accent);border-color:var(--accent);color:#fff;opacity:1}
  .esq,.dir{top:50%;transform:translateY(-50%);width:32px;height:52px}
  .esq{left:10px}.dir{right:10px}
  .cima,.baixo{left:50%;transform:translateX(-50%);width:52px;height:32px}
  .cima{top:10px}.baixo{bottom:10px}
  @media(hover:none){.seta{opacity:.58}}

  /* Live Detection HUD (bottom-left, crisp dark matte, zero blur) */
  #now{position:absolute;left:10px;bottom:10px;display:flex;flex-wrap:wrap;gap:6px;
       pointer-events:none;z-index:2;max-width:calc(100% - 20px)}
  #now:empty{display:none}
  .tag{display:inline-flex;align-items:center;gap:5px;padding:3px 8px;border-radius:4px;
       font:600 11px/1.2 var(--font-mono);font-variant-numeric:tabular-nums;
       background:rgba(9,9,11,.88);color:var(--text);border:1px solid var(--border-strong);
       border-left-width:3px}
  .tag.pessoa{border-left-color:var(--cat-pessoa);color:#fde68a}
  .tag.animal{border-left-color:var(--cat-animal);color:#bbf7d0}
  .tag.veiculo{border-left-color:var(--cat-veiculo);color:#bae6fd}

  /* PTZ Presets Strip */
  #pos{display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding:8px 12px;
       background:var(--bg-surface);border-top:1px solid var(--border);flex:none}
  .pos-lbl{font:600 10px/1 var(--font-mono);letter-spacing:.08em;text-transform:uppercase;
           color:var(--text-3);margin-right:2px}
  .preset-grp{display:inline-flex;align-items:center}
  .preset-grp button{height:26px;background:var(--bg-elevated);color:var(--text);
                     border:1px solid var(--border-strong);cursor:pointer;font-size:12px;
                     transition:background .12s,border-color .12s,color .12s}
  .preset-grp .ir{display:inline-flex;align-items:center;gap:5px;padding:0 9px;
                  border-radius:4px 0 0 4px}
  .preset-grp .ir:hover{background:var(--bg-hover)}
  .preset-grp .ir.moving{background:var(--accent-soft);border-color:var(--accent);color:#93c5fd}
  .preset-grp .x{padding:0 7px;margin-left:-1px;border-radius:0 4px 4px 0;color:var(--text-3)}
  .preset-grp .x:hover{color:var(--text);background:var(--bg-hover)}
  .preset-grp .x.confirm{background:rgba(239,68,68,.2);border-color:rgba(239,68,68,.55);
                         color:#fca5a5;font:600 11px var(--font-mono);padding:0 8px}
  #salvar{height:26px;padding:0 9px;border-radius:4px;border:1px dashed var(--border-strong);
          background:transparent;color:var(--text-2);font-size:12px;cursor:pointer;
          display:inline-flex;align-items:center;gap:4px}
  #salvar:hover{color:var(--text);border-color:#52525b;background:var(--bg-elevated)}
  .pos-form{display:inline-flex;align-items:center;gap:4px}
  .pos-form input{height:26px;width:150px;padding:0 8px;border-radius:4px;
                  border:1px solid var(--accent);background:var(--bg-app);color:var(--text);
                  font-size:12px}
  .pos-form button{height:26px;padding:0 8px;border-radius:4px;border:1px solid var(--border-strong);
                   background:var(--bg-elevated);color:var(--text);font-size:12px;cursor:pointer}
  .pos-form button.ok-save{background:var(--accent);border-color:var(--accent);color:#fff}

  /* Events Sidebar */
  .lista{display:flex;flex-direction:column;min-width:0;min-height:0;
         background:var(--bg-surface);border-left:1px solid var(--border)}
  .lista-hdr{display:flex;align-items:center;justify-content:space-between;gap:8px;
             padding:10px 14px;border-bottom:1px solid var(--border);flex:none}
  .lista-hdr h2{font:600 11px/1 var(--font-mono);text-transform:uppercase;letter-spacing:.08em;
                color:var(--text-2);margin:0;display:flex;align-items:center;gap:7px}
  #ev-count{font:600 11px/1 var(--font-mono);font-variant-numeric:tabular-nums;
            padding:2px 6px;border-radius:4px;background:var(--bg-elevated);
            border:1px solid var(--border);color:var(--text-2)}
  .lista-hdr a{font-size:12px;color:#93c5fd;text-decoration:none}
  .lista-hdr a:hover{text-decoration:underline}

  #log{list-style:none;margin:0;padding:0;overflow-y:auto;flex:1;min-height:0}
  .ev-item{padding:11px 14px;border-bottom:1px solid var(--border);
           border-left:2px solid transparent;transition:background .12s}
  .ev-item:hover{background:rgba(255,255,255,.02)}
  .ev-item.cat-pessoa{border-left-color:var(--cat-pessoa)}
  .ev-item.cat-animal{border-left-color:var(--cat-animal)}
  .ev-item.cat-veiculo{border-left-color:var(--cat-veiculo)}
  .ev-top{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
  .ev-time{font:500 12px/1 var(--font-mono);font-variant-numeric:tabular-nums;color:var(--text-2)}
  .ev-title{font-weight:600;color:var(--text);font-size:13px}
  .ev-silent{display:inline-flex;align-items:center;color:var(--warn)}
  .ev-actions{margin-left:auto;display:inline-flex;align-items:center;gap:5px}
  .ev-msg{margin:3px 0 0;font-size:12px;color:var(--text-2)}
  .ev-thumb-btn{display:block;width:100%;padding:0;margin-top:8px;border:1px solid var(--border);
                border-radius:5px;overflow:hidden;background:#000;cursor:pointer;line-height:0;
                transition:border-color .12s}
  .ev-thumb-btn:hover{border-color:var(--border-strong)}
  .ev-thumb-btn img{display:block;width:100%;aspect-ratio:16/9;object-fit:cover;background:#000}
  .mais{font:500 11px/1 var(--font-mono);font-variant-numeric:tabular-nums;color:#93c5fd;
        text-decoration:none;padding:3px 6px;border-radius:4px;background:var(--bg-elevated);
        border:1px solid var(--border)}
  .mais:hover{border-color:var(--border-strong);color:#bfdbfe}
  .ver-vid{display:inline-flex;align-items:center;gap:4px;padding:3px 7px;border-radius:4px;
           border:1px solid rgba(59,130,246,.4);background:rgba(37,99,235,.18);color:#bfdbfe;
           font:600 11px/1 var(--font-mono);cursor:pointer;transition:background .12s}
  .ver-vid:hover{background:var(--accent);border-color:var(--accent);color:#fff}
  .rec{display:inline-flex;align-items:center;gap:4px;padding:3px 6px;border-radius:4px;
       font:600 10px/1 var(--font-mono);background:rgba(239,68,68,.18);color:#fecaca;
       border:1px solid rgba(239,68,68,.4)}
  .empty{color:var(--text-3);padding:32px 16px;text-align:center;font-size:12px}

  .lista-ftr{display:flex;gap:8px;padding:9px 14px;border-top:1px solid var(--border);
             background:var(--bg-surface);flex:none}
  .lista-ftr a{flex:1;display:inline-flex;align-items:center;justify-content:center;gap:6px;
               height:30px;border-radius:5px;border:1px solid var(--border-strong);
               background:var(--bg-elevated);color:var(--text-2);text-decoration:none;
               font-size:12px;font-weight:500;transition:background .12s,color .12s}
  .lista-ftr a:hover{background:var(--bg-hover);color:var(--text)}

  /* Modals (Video + Photo Preview) */
  .modal{position:fixed;inset:0;background:rgba(9,9,11,.94);display:flex;flex-direction:column;
         align-items:center;justify-content:center;gap:10px;z-index:30;padding:14px}
  .modal[hidden]{display:none}
  .modal-bar{width:min(1040px,96vw);display:flex;flex-wrap:wrap;align-items:center;gap:8px;
             padding:8px 12px;background:var(--bg-surface);border:1px solid var(--border);
             border-radius:6px}
  .modal-tit{font:500 12px var(--font-mono);font-variant-numeric:tabular-nums;color:var(--text);
             margin-right:auto}
  .modal video,.modal img{max-width:min(1040px,96vw);max-height:76vh;border-radius:6px;
                          border:1px solid var(--border);background:#000;display:block}
  #verro{color:#fcd34d;font-size:12px;text-align:center;max-width:540px}

  #aviso{text-align:center;color:var(--text-2);padding:32px 16px;font-size:13px}
  #aviso[hidden]{display:none}

  /* Standalone PiP mode (abrir-pip.sh?pip=1) */
  body.so-pip header,body.so-pip .lista{display:none}
  body.so-pip main{grid-template-columns:1fr;height:100vh}

  /* Responsive: Tablet & Mobile down to 360px */
  @media(max-width:959px){
    html,body{height:auto}
    main{display:flex;flex-direction:column;height:auto;min-height:0;overflow:visible}
    .cam{min-height:0;aspect-ratio:16/9}
    .lista{border-left:0;border-top:1px solid var(--border)}
    #log{overflow-y:visible}
    #focus{display:none}
  }
  @media(max-width:600px){
    header{padding:8px 10px;gap:8px}
    .hdr-right{margin-left:0;width:100%;justify-content:space-between}
    #modobox{flex:1;min-width:0}
    .barra{padding:6px 8px;gap:6px}
    #meta{display:none}
    .btn{height:32px}
    .btn-icon{width:32px}
    .nav-tab{padding:5px 8px}
    #pos{padding:8px 10px}
    .ev-item{padding:10px 12px}
  }
  @media(max-width:480px){
    .nav-tabs{width:100%}
    .nav-tab{flex:1;justify-content:center;padding:6px 6px}
    .local-tag{display:none}
    .barra-right{width:100%;justify-content:flex-end}
    #pip span{display:none}
    #pip{width:32px;padding:0}
  }
</style></head><body>
<header>
  <div class="brand">
    <span class="brand-ic" aria-hidden="true"><svg class="ic" viewBox="0 0 24 24"><path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/><circle cx="12" cy="13" r="3"/></svg></span>
    <h1>Camera Monitor</h1>{{LOCAL}}
  </div>
  <nav class="nav-tabs" aria-label="Navegação principal">
    <a class="nav-tab on" href="/">Ao vivo</a>
    <a id="hist" class="nav-tab" href="/historico" title="Todas as fotos de alerta por dia">Histórico</a>
    <a id="vids" class="nav-tab" href="/videos" title="Gravações de 10s dos alertas">Vídeos</a>
  </nav>
  <div class="hdr-right">
    <div id="modobox">
      <span id="push-dot" class="push-dot" title="Push ativo"></span>
      <select id="modo" aria-label="Modo de notificações push" title="Push no celular quando houver alerta (as fotos continuam sendo gravadas)">
        <option value="armado">Push ativo</option>
        <option value="em_casa">Em casa (sem push)</option>
        <option value="horario">Horário silencioso</option>
      </select>
      <span id="horario" hidden><input type="time" id="ini" aria-label="Início"><span aria-hidden="true">–</span><input type="time" id="fim" aria-label="Fim"></span>
      <span id="push" hidden></span>
    </div>
    <button id="pip" class="btn" title="Abrir janela flutuante com controles (Document PiP)">
      <svg class="ic" viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="14" rx="2"/><rect x="12" y="10" width="7" height="6" rx="1"/></svg>
      <span>PiP</span>
    </button>
  </div>
</header>
<main>
  <!-- #painel é movido inteiro para a janela de PiP: os controles vão junto, com
       os mesmos nós do DOM, então todos os handlers continuam valendo -->
  <div id="painel">
    <div class="barra">
      <div class="barra-left">
        <span id="st-pill"><span id="st"></span><span id="st-txt">CONECTANDO</span></span>
        <span id="rec-badge" hidden><span class="rec-dot"></span>REC 10s</span>
        <div id="meta" aria-label="Telemetria do stream"></div>
      </div>
      <div class="barra-right">
        <button id="snd" class="btn btn-icon" title="Bipe de alerta no navegador" aria-label="Bipe de alerta"></button>
        <button id="au" class="btn btn-icon" title="Áudio ao vivo da câmera (M)" aria-label="Áudio da câmera"></button>
        <button id="aual" class="btn btn-auto" title="Ligar áudio automaticamente por 20s ao detectar" aria-label="Áudio automático no alerta"></button>
        <span class="sep" aria-hidden="true"></span>
        <button id="snap" class="btn btn-icon" title="Capturar foto do quadro atual (S)" aria-label="Capturar snapshot">
          <svg class="ic" viewBox="0 0 24 24"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>
        </button>
        <button id="hd" class="btn" hidden title="Vídeo em alta definição (stream principal HLS)">HD</button>
        <button id="focus" class="btn btn-icon" title="Modo foco: expandir vídeo (F)" aria-label="Modo foco">
          <svg class="ic" viewBox="0 0 24 24"><rect x="3" y="3" width="18" height="18" rx="2"/><line x1="15" y1="3" x2="15" y2="21"/></svg>
        </button>
        <button id="fs" class="btn btn-icon" title="Tela cheia" aria-label="Tela cheia">
          <svg class="ic" viewBox="0 0 24 24"><polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/></svg>
        </button>
      </div>
    </div>
    <div class="cam">
      <img src="/stream" alt="Stream ao vivo da câmera">
      <video id="vid" muted playsinline hidden></video>
      <canvas id="cx" hidden></canvas>
      <div id="offline" hidden><strong>Sem sinal de vídeo</strong><span id="offline-sub">Aguardando reconexão com a câmera…</span></div>
      <button class="seta cima" data-d="cima" title="Inclinar para cima" aria-label="Inclinar para cima"><svg class="ic" viewBox="0 0 24 24"><polyline points="18 15 12 9 6 15"/></svg></button>
      <button class="seta esq" data-d="esquerda" title="Girar para a esquerda" aria-label="Girar para a esquerda"><svg class="ic" viewBox="0 0 24 24"><polyline points="15 18 9 12 15 6"/></svg></button>
      <button class="seta dir" data-d="direita" title="Girar para a direita" aria-label="Girar para a direita"><svg class="ic" viewBox="0 0 24 24"><polyline points="9 18 15 12 9 6"/></svg></button>
      <button class="seta baixo" data-d="baixo" title="Inclinar para baixo" aria-label="Inclinar para baixo"><svg class="ic" viewBox="0 0 24 24"><polyline points="6 9 12 15 18 9"/></svg></button>
      <div id="now"></div>
    </div>
    <div id="pos"></div>
  </div>
  <aside class="lista" aria-label="Eventos recentes">
    <div class="lista-hdr">
      <h2>Eventos recentes <span id="ev-count">0</span></h2>
      <a href="/historico">Ver tudo →</a>
    </div>
    <ul id="log"><li class="empty">Nenhum evento registrado ainda.</li></ul>
    <div class="lista-ftr">
      <a href="/historico">Todas as fotos</a>
      <a href="/videos">Clipes gravados</a>
    </div>
  </aside>
</main>
<p id="aviso" hidden>Monitor aberto na janela flutuante (PiP).</p>
<div id="vmodal" class="modal" hidden>
  <div class="modal-bar">
    <span id="vtit" class="modal-tit"></span>
    <a id="vdl" class="btn" target="_blank" download>Baixar MP4</a>
    <button id="vfechar" class="btn btn-icon" title="Fechar (Esc)" aria-label="Fechar"><svg class="ic" viewBox="0 0 24 24"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg></button>
  </div>
  <video id="vplay" controls playsinline></video>
  <div id="verro" hidden>Este navegador não conseguiu decodificar o clipe. Tente Chrome, Edge ou Safari, ou baixe o vídeo.</div>
</div>
<div id="fmodal" class="modal" hidden>
  <div class="modal-bar">
    <span id="ftit" class="modal-tit"></span>
    <a id="fvis" class="btn" hidden>Ver visita</a>
    <a id="fabrir" class="btn" target="_blank">Abrir original</a>
    <button id="ffechar" class="btn btn-icon" title="Fechar (Esc)" aria-label="Fechar"><svg class="ic" viewBox="0 0 24 24"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg></button>
  </div>
  <img id="fimg" alt="Foto do evento">
</div>
<script>
const IC={
  bellOn:'<svg class="ic" viewBox="0 0 24 24"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/></svg>',
  bellOff:'<svg class="ic" viewBox="0 0 24 24"><path d="M13.73 21a2 2 0 0 1-3.46 0"/><path d="M18.63 13A17.89 17.89 0 0 1 18 8"/><path d="M6.26 6.26A5.86 5.86 0 0 0 6 8c0 7-3 9-3 9h14"/><path d="M18 8a6 6 0 0 0-9.33-5"/><line x1="1" y1="1" x2="23" y2="23"/></svg>',
  volOn:'<svg class="ic" viewBox="0 0 24 24"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>',
  volOff:'<svg class="ic" viewBox="0 0 24 24"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/></svg>',
  autoOn:'<svg class="ic" viewBox="0 0 24 24"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/></svg><span>20s</span>',
  autoOff:'<svg class="ic" viewBox="0 0 24 24"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/></svg><span>20s</span>',
  pin:'<svg class="ic" style="width:12px;height:12px" viewBox="0 0 24 24"><path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/></svg>',
  home:'<svg class="ic" style="width:13px;height:13px" viewBox="0 0 24 24"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg>',
  play:'<svg class="ic" style="width:11px;height:11px;fill:currentColor;stroke:none" viewBox="0 0 24 24"><polygon points="6 4 20 12 6 20 6 4"/></svg>',
  cam:'<svg class="ic" viewBox="0 0 24 24"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>',
  check:'<svg class="ic" viewBox="0 0 24 24"><polyline points="20 6 9 17 4 12"/></svg>'
};
const esc=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmtUp=s=>{ s=Math.max(0,s|0); const d=Math.floor(s/86400),h=Math.floor((s%86400)/3600),m=Math.floor((s%3600)/60);
  return d?`${d}d ${h}h`:h?`${h}h ${m}m`:`${m}m`; };
const evCat=e=>{ const p=e.photo||''; if(p.endsWith('_pessoa.jpg')) return 'pessoa';
  if(p.endsWith('_animal.jpg')) return 'animal'; if(p.endsWith('_veiculo.jpg')) return 'veiculo'; return ''; };

let ctx=null, lastEv=null, lastLogHtml='', wasConn=null;
let hls=null, hdHist=[], quadro=null;
// guardados uma vez: quando o painel vai para o PiP, document.getElementById
// daqui deixa de achá-los (eles passam a viver no documento da outra janela)
const painel=document.getElementById('painel'),
      camBox=painel.querySelector('.cam'),
      img=painel.querySelector('.cam img'),
      vid=painel.querySelector('#vid'),
      cx=painel.querySelector('#cx'),
      hdb=painel.querySelector('#hd'),
      elStPill=document.getElementById('st-pill'),
      elStTxt=document.getElementById('st-txt'),
      elRec=document.getElementById('rec-badge'),
      elMeta=document.getElementById('meta'),
      elOffline=document.getElementById('offline'),
      elOfflineSub=document.getElementById('offline-sub'),
      elNow=document.getElementById('now'),
      elLog=document.getElementById('log'),
      elEvCount=document.getElementById('ev-count'),
      snd=document.getElementById('snd'),
      au=document.getElementById('au'),
      aual=document.getElementById('aual'),
      snapBtn=document.getElementById('snap'),
      focusBtn=document.getElementById('focus'),
      fsBtn=document.getElementById('fs');

function setSnd(on){
  snd.classList.toggle('on',on); snd.innerHTML=on?IC.bellOn:IC.bellOff;
  snd.title=on?'Bipe de alerta ligado':'Bipe de alerta desligado';
  localStorage.setItem('snd',on?'1':'0');
}
setSnd(false);
snd.onclick=()=>{ const on=!ctx; if(on){ctx=new AudioContext(); beep();} else {ctx.close(); ctx=null;} setSnd(on); };
if(localStorage.getItem('snd')==='1'){ snd.title='Clique em qualquer ponto para reativar o bipe'; }
document.addEventListener('click',()=>{ if(!ctx && localStorage.getItem('snd')==='1'){ ctx=new AudioContext(); setSnd(true); } });
function beep(){
  if(!ctx) return;
  for(let i=0;i<3;i++){ const o=ctx.createOscillator(), g=ctx.createGain();
    o.connect(g); g.connect(ctx.destination); o.frequency.value=880;
    const t=ctx.currentTime+i*0.25; g.gain.setValueAtTime(0.3,t); g.gain.exponentialRampToValueAtTime(0.001,t+0.2);
    o.start(t); o.stop(t+0.2); }
}

// Focus / Theater mode (desktop sidebar collapse)
function setFocus(on){
  document.body.classList.toggle('focus-mode',on);
  focusBtn.classList.toggle('on',on);
  focusBtn.title=on?'Mostrar painel de eventos (F)':'Modo foco: expandir vídeo (F)';
  localStorage.setItem('focus',on?'1':'0');
}
if(localStorage.getItem('focus')==='1') setFocus(true);
focusBtn.onclick=()=>setFocus(!document.body.classList.contains('focus-mode'));

// Fullscreen
fsBtn.onclick=()=>{
  const doc=painel.ownerDocument;
  if(doc.fullscreenElement) doc.exitFullscreen().catch(()=>{});
  else (camBox.requestFullscreen?camBox:painel).requestFullscreen().catch(()=>{});
};

// Snapshot (client-side frame capture, zero server CPU)
snapBtn.onclick=()=>{
  try{
    const src=hls?vid:img;
    const w=hls?(vid.videoWidth||0):(img.naturalWidth||0);
    const h=hls?(vid.videoHeight||0):(img.naturalHeight||0);
    if(!w||!h) return;
    const c=document.createElement('canvas'); c.width=w; c.height=h;
    const g=c.getContext('2d'); g.drawImage(src,0,0,w,h);
    const a=document.createElement('a');
    const dt=new Date(); const p=n=>String(n).padStart(2,'0');
    a.download=`camera_${dt.getFullYear()}${p(dt.getMonth()+1)}${p(dt.getDate())}_${p(dt.getHours())}${p(dt.getMinutes())}${p(dt.getSeconds())}.png`;
    a.href=c.toDataURL('image/png'); a.click();
    snapBtn.classList.add('ok'); snapBtn.innerHTML=IC.check;
    setTimeout(()=>{ snapBtn.classList.remove('ok'); snapBtn.innerHTML=IC.cam; },1200);
  }catch(e){}
};

function renderMeta(s){
  const parts=[];
  if(hls){
    const vw=vid.videoWidth, vh=vid.videoHeight;
    parts.push(`<span class="mchip">${vw&&vh?`${vw}×${vh} HLS`:'HD HLS'}</span>`);
  }else if(s.quadro){
    parts.push(`<span class="mchip">${s.quadro[0]}×${s.quadro[1]}</span>`);
  }
  if(typeof s.fps==='number' && s.connected){
    parts.push(`<span class="mchip" title="Configurado: ${s.fps_cfg||s.fps} fps">${s.fps.toFixed(1)} fps</span>`);
  }
  if(s.model) parts.push(`<span class="mchip" title="Detector ativo">${esc(s.model)}</span>`);
  if(s.r2) parts.push('<span class="mchip r2" title="Armazenamento Cloudflare R2 ativo">R2</span>');
  if(s.server_time) parts.push(`<span class="mchip" title="Uptime: ${fmtUp(s.uptime_s||0)}">${esc(s.server_time)}</span>`);
  elMeta.innerHTML=parts.join('');
}

async function tick(){
  try{
    const resp=await fetch('/status');
    if(!resp.ok) throw new Error('http '+resp.status);
    const s=await resp.json();
    elStPill.className=s.connected?'on':'';
    elStTxt.textContent=s.connected?'AO VIVO':'SEM SINAL';
    elRec.hidden=!s.gravando;
    elOffline.hidden=!!s.connected;
    if(!s.connected) elOfflineSub.textContent='Câmera desconectada · aguardando sinal…';
    if(wasConn===false && s.connected && !hls){ img.src='/stream?t='+Date.now(); }
    wasConn=!!s.connected;
    renderMeta(s);
    elNow.innerHTML=s.detections.length
      ? s.detections.map(d=>`<span class="tag ${esc(d.category)}">${esc(d.label)} ${Math.round(d.confidence*100)}%</span>`).join('')
      : '';
    const newest=s.events[0]?s.events[0].time+s.events[0].photo:null;
    if(lastEv!==null && newest && newest!==lastEv){ beep(); pipAlert(); audioNoAlerta(); }
    lastEv=newest||'';
    mostraPush(s.push);
    quadro=s.quadro;
    if(s.det_ts && (!hdHist.length || hdHist[hdHist.length-1].ts!==s.det_ts)){
      hdHist.push({ts:s.det_ts, dets:s.detections}); if(hdHist.length>80) hdHist.shift(); }
    if(hdb.hidden && s.hd){ hdb.hidden=false; if(localStorage.getItem('hd')==='1' && hevcOk) hdLiga(true); }
    elEvCount.textContent=String(s.events.length);
    const logHtml=s.events.length
      ? s.events.map(e=>{
          const cat=evCat(e), tit=esc(e.title), msg=esc(e.msg), tm=esc(e.time);
          const vis=e.visita?encodeURIComponent(e.visita):'';
          const ph=e.photo?encodeURIComponent(e.photo):'';
          return `<li class="ev-item ${cat?'cat-'+cat:''}">
            <div class="ev-top">
              <time class="ev-time">${tm}</time>
              <span class="ev-title">${tit}</span>
              ${e.silencioso?`<span class="ev-silent" title="Em casa: sem push">${IC.home}</span>`:''}
              <span class="ev-actions">
                ${e.fotos>1?`<a class="mais" href="/historico?visita=${vis}">+${e.fotos-1}</a>`:''}
                ${e.gravando?'<span class="rec"><span class="rec-dot"></span>REC</span>':(e.video?`<button class="ver-vid" data-v="${esc(e.video)}" data-t="${tm} · ${tit}">${IC.play}10s</button>`:'')}
              </span>
            </div>
            <div class="ev-msg">${msg}</div>
            ${e.photo?`<button class="ev-thumb-btn" data-p="${ph}" data-t="${tm} · ${tit} — ${msg}" data-vis="${vis}" title="Ampliar foto"><img src="/fotos/${ph}" loading="lazy" alt="${tit}"></button>`:''}
          </li>`;
        }).join('')
      : '<li class="empty">Nenhum evento registrado ainda.</li>';
    if(logHtml!==lastLogHtml){ elLog.innerHTML=logHtml; lastLogHtml=logHtml; }
  }catch(e){
    elStPill.className='warn';
    elStTxt.textContent='RECONECTANDO';
    elOffline.hidden=false;
    elOfflineSub.textContent='Reconectando ao servidor…';
  }
}

// Video & Photo Modals
const vmodal=document.getElementById('vmodal'), vplay=document.getElementById('vplay'),
      vtit=document.getElementById('vtit'), vdl=document.getElementById('vdl'), verro=document.getElementById('verro');
function abreVideo(nome, tit){
  fechaFoto();
  verro.hidden=true; vtit.textContent=tit||nome;
  const u='/videos/'+encodeURIComponent(nome);
  vdl.href=u; vdl.download=nome; vplay.src=u; vmodal.hidden=false; vplay.play().catch(()=>{});
}
function fechaVideo(){ vplay.pause(); vplay.removeAttribute('src'); vplay.load(); vmodal.hidden=true; }
vplay.onerror=()=>{ if(vplay.getAttribute('src')) verro.hidden=false; };
document.getElementById('vfechar').onclick=fechaVideo;
vmodal.onclick=e=>{ if(e.target===vmodal) fechaVideo(); };

const fmodal=document.getElementById('fmodal'), fimg=document.getElementById('fimg'),
      ftit=document.getElementById('ftit'), fabrir=document.getElementById('fabrir'), fvis=document.getElementById('fvis');
function abreFoto(photoEnc, tit, visEnc){
  fechaVideo();
  const u='/fotos/'+photoEnc;
  fimg.src=u; ftit.textContent=tit||''; fabrir.href=u;
  if(visEnc){ fvis.href='/historico?visita='+visEnc; fvis.hidden=false; } else fvis.hidden=true;
  fmodal.hidden=false;
}
function fechaFoto(){ fmodal.hidden=true; fimg.removeAttribute('src'); }
document.getElementById('ffechar').onclick=fechaFoto;
fmodal.onclick=e=>{ if(e.target===fmodal) fechaFoto(); };

elLog.onclick=e=>{
  const bv=e.target.closest('.ver-vid');
  if(bv){ abreVideo(bv.dataset.v, bv.dataset.t); return; }
  const bf=e.target.closest('.ev-thumb-btn');
  if(bf){ abreFoto(bf.dataset.p, bf.dataset.t, bf.dataset.vis); }
};

document.addEventListener('keydown',e=>{
  if(e.key==='Escape'){
    if(!vmodal.hidden) return fechaVideo();
    if(!fmodal.hidden) return fechaFoto();
    if(posAdding){ posAdding=false; renderPos(); }
    return;
  }
  const tag=(e.target&&e.target.tagName)||'';
  if(tag==='INPUT'||tag==='SELECT'||tag==='TEXTAREA'||e.ctrlKey||e.metaKey||e.altKey) return;
  if(!vmodal.hidden||!fmodal.hidden) return;
  if(e.key==='f'||e.key==='F'){ if(window.innerWidth>=960) focusBtn.click(); }
  else if(e.key==='m'||e.key==='M'){ au.click(); }
  else if(e.key==='s'||e.key==='S'){ snapBtn.click(); }
});

// Áudio da câmera: /audio manda PCM16 16 kHz; tocamos com Web Audio (fila de ~150 ms)
let actx=null, auAbort=null;
function setAu(on){
  au.classList.toggle('on',on); au.innerHTML=on?IC.volOn:IC.volOff;
  au.title=on?'Áudio da câmera ligado (M)':'Áudio da câmera desligado (M)';
  localStorage.setItem('cam',on?'1':'0');
}
setAu(false);
async function camAudio(on){
  if(auAbort){ auAbort.abort(); auAbort=null; }
  if(!on) return;
  const ab=auAbort=new AbortController(); actx=actx||new AudioContext(); actx.resume();
  try{
    const rd=(await fetch('/audio',{signal:ab.signal})).body.getReader();
    let t=0, carry=new Uint8Array(0);
    for(;;){
      const {value,done}=await rd.read(); if(done) break;
      const b=new Uint8Array(carry.length+value.length); b.set(carry); b.set(value,carry.length);
      const n=b.length>>1, pcm=new Int16Array(b.buffer,0,n); carry=b.slice(n*2);
      if(!n) continue;
      const buf=actx.createBuffer(1,n,16000), f=buf.getChannelData(0);
      for(let i=0;i<n;i++) f[i]=pcm[i]/32768;
      const src=actx.createBufferSource(); src.buffer=buf; src.connect(actx.destination);
      if(t<actx.currentTime) t=actx.currentTime+0.15;
      src.start(t); t+=buf.duration;
    }
  }catch(e){}
  if(auAbort===ab){ setTimeout(()=>camAudio(true),2000); }
}
au.onclick=()=>{ const on=!auAbort; camAudio(on); setAu(on); porAlerta=false; };

// Áudio automático por 20s quando chega notificação
const ALERTA_S=20;
let porAlerta=false, alertaTimer=null;
function setAual(on){
  aual.classList.toggle('on',on); aual.innerHTML=on?IC.autoOn:IC.autoOff;
  aual.title=(on?'Ligado: ':'Desligado: ')+'áudio automático por 20s ao detectar';
  localStorage.setItem('aual',on?'1':'0');
}
setAual(localStorage.getItem('aual')==='1');
aual.onclick=()=>{ const on=!aual.classList.contains('on');
  if(on){ actx=actx||new AudioContext(); actx.resume(); }
  setAual(on); };
function audioNoAlerta(){
  if(localStorage.getItem('aual')!=='1') return;
  if(!auAbort){ camAudio(true); setAu(true); porAlerta=true; }
  clearTimeout(alertaTimer);
  alertaTimer=setTimeout(()=>{ if(porAlerta){ camAudio(false); setAu(false); porAlerta=false; } }, ALERTA_S*1000);
}
if(localStorage.getItem('cam')==='1'){ au.title='Clique em qualquer ponto para reativar o áudio'; }
document.addEventListener('click',()=>{
  if(!auAbort && localStorage.getItem('cam')==='1'){ camAudio(true); setAu(true); }
  if(localStorage.getItem('aual')==='1'){ actx=actx||new AudioContext(); actx.resume(); }
});

// PTZ direções
let segurando=null;
async function girar(d){
  segurando=d;
  do{ try{ await fetch('/ptz/'+d,{method:'POST'}); }catch(e){ break; } }while(segurando===d);
}
function passo(d){ girar(d); segurando=null; }
painel.querySelectorAll('.seta').forEach(b=>{
  b.onpointerdown=e=>{ e.preventDefault(); girar(b.dataset.d); };
  b.onpointerup=b.onpointerleave=b.onpointercancel=()=>{ segurando=null; };
  b.oncontextmenu=e=>e.preventDefault();
});

// Posições salvas (PTZ presets): inline save + two-step delete
const elPos=document.getElementById('pos');
let posList=[], posAdding=false, posConfirm=null, posConfirmTimer=null;
function renderPos(){
  const items=posList.map(n=>{
    const ne=esc(n), conf=posConfirm===n;
    return `<span class="preset-grp"><button class="ir" data-n="${ne}" title="Ir para ${ne}">${IC.pin}${ne}</button><button class="x${conf?' confirm':''}" data-n="${ne}" title="${conf?'Clique novamente para apagar':'Apagar '+ne}">${conf?'Apagar?':'×'}</button></span>`;
  }).join('');
  const add=posAdding
    ? '<form class="pos-form" id="pos-form"><input id="pos-inp" type="text" maxlength="30" placeholder="Nome (ex.: portão)" autocomplete="off"><button type="submit" class="ok-save">Salvar</button><button type="button" id="pos-cancel">Cancelar</button></form>'
    : '<button id="salvar" title="Salvar a posição atual da câmera">+ Salvar posição</button>';
  elPos.innerHTML='<span class="pos-lbl">PTZ</span>'+items+add;
  if(posAdding){ const inp=elPos.querySelector('#pos-inp'); if(inp) inp.focus(); }
}
async function posicoes(){
  try{ posList=await (await fetch('/posicoes')).json(); renderPos(); }catch(e){}
}
elPos.onclick=async e=>{
  const b=e.target.closest('button'); if(!b) return;
  const url=n=>'/posicoes/'+encodeURIComponent(n);
  if(b.id==='salvar'){ posAdding=true; renderPos(); return; }
  if(b.id==='pos-cancel'){ posAdding=false; renderPos(); return; }
  if(b.type==='submit') return;
  if(b.classList.contains('x')){
    const n=b.dataset.n;
    if(posConfirm!==n){
      posConfirm=n; clearTimeout(posConfirmTimer);
      posConfirmTimer=setTimeout(()=>{ posConfirm=null; renderPos(); },3000);
      renderPos(); return;
    }
    posConfirm=null; clearTimeout(posConfirmTimer);
    await fetch(url(n),{method:'DELETE'});
    posicoes();
  }else if(b.classList.contains('ir')){
    segurando=null; b.classList.add('moving');
    await fetch(url(b.dataset.n),{method:'POST'});
    setTimeout(()=>b.classList.remove('moving'),1200);
  }
};
elPos.onsubmit=async e=>{
  e.preventDefault();
  const inp=elPos.querySelector('#pos-inp');
  const n=(inp&&inp.value||'').trim(); if(!n) return;
  const r=await fetch('/posicoes/'+encodeURIComponent(n),{method:'PUT'});
  if(!r.ok){ alert(await r.text()); return; }
  posAdding=false; posicoes();
};
posicoes();

if('mediaSession' in navigator){
  navigator.mediaSession.metadata=new MediaMetadata({title:'Camera Monitor',artist:'Anterior / Próximo giram a câmera'});
  navigator.mediaSession.setActionHandler('previoustrack',()=>passo('esquerda'));
  navigator.mediaSession.setActionHandler('nexttrack',()=>passo('direita'));
}

// PiP: janela flutuante com o painel inteiro dentro (Document PiP).
const pip=document.getElementById('pip');
let pipWin=null;
pip.onclick=async()=>{
  if(pipWin){ pipWin.close(); return; }
  if(!window.documentPictureInPicture){
    alert('Esta janela flutuante precisa de Chrome ou Edge 116+.'); return; }
  pipWin=await documentPictureInPicture.requestWindow({width:500,height:345,disallowReturnToOpener:true});
  document.querySelectorAll('style').forEach(e=>pipWin.document.head.append(e.cloneNode(true)));
  const extra=pipWin.document.createElement('style');
  extra.textContent='html,body{height:100%;margin:0;background:#09090b}#painel{height:100vh}#meta,#focus{display:none}';
  pipWin.document.head.append(extra);
  pipWin.document.body.append(painel);
  if(hls) vid.play().catch(()=>{});
  document.getElementById('aviso').hidden=false;
  pipWin.addEventListener('pagehide',()=>{
    document.querySelector('main').prepend(painel);
    if(hls) vid.play().catch(()=>{});
    document.getElementById('aviso').hidden=true; pipWin=null;
  });
};
if(location.search.includes('pip=1')){
  document.body.classList.add('so-pip');
  document.addEventListener('click',()=>{ if(!pipWin) pip.click(); },{once:true});
}
function pipAlert(){
  painel.classList.add('alerting');
  setTimeout(()=>{ painel.classList.remove('alerting'); },2400);
}

// Modo em casa
const selModo=document.getElementById('modo'), elHor=document.getElementById('horario'),
      ini=document.getElementById('ini'), fim=document.getElementById('fim'),
      elPush=document.getElementById('push'), elPushDot=document.getElementById('push-dot');
function mostraPush(p){
  elPushDot.className=p?'push-dot':'push-dot off';
  elPushDot.title=p?'Push ativo':'Push silenciado';
  elPush.hidden=selModo.value!=='horario';
  elPush.textContent=p?'PUSH ON':'SILENCIOSO';
  elPush.className=p?'':'off';
}
function mostraModo(m){
  selModo.value=m.modo; ini.value=m.inicio; fim.value=m.fim;
  elHor.hidden=m.modo!=='horario'; mostraPush(m.push);
}
async function salvaModo(){
  try{
    const r=await fetch('/modo',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({modo:selModo.value,inicio:ini.value,fim:fim.value})});
    if(r.ok) mostraModo(await r.json()); else alert(await r.text());
  }catch(e){}
}
selModo.onchange=salvaModo;
ini.onchange=fim.onchange=()=>{ if(ini.value&&fim.value) salvaModo(); };
fetch('/modo').then(r=>r.json()).then(mostraModo).catch(()=>{});

// HD: HLS do stream principal (H.265 copiado pelo MediaMTX) + canvas de detecções
const HLSJS='https://cdn.jsdelivr.net/npm/hls.js@1.7.3/dist/hls.min.js',
      HLSJS_SRI='sha384-cciJ0zi8d1uMKC2zJd7jvPY4HQt7W4ByUI/FlMkltvBi31aW61rcpVBhpmW8/NwX';
const COR={pessoa:'#f59e0b',animal:'#22c55e',veiculo:'#38bdf8'};
const MSE=window.ManagedMediaSource||window.MediaSource;
const hevcOk=!!MSE && ['hvc1.1.6.L93.B0','hev1.1.6.L93.B0'].some(c=>MSE.isTypeSupported(`video/mp4; codecs="${c}"`));
if(!hevcOk){ hdb.disabled=true; hdb.title='Este navegador não decodifica H.265 (tente Chrome, Edge ou Safari)'; }
function carregaHlsJs(){
  return window.Hls ? Promise.resolve() : new Promise((ok,erro)=>{
    const sc=document.createElement('script'); sc.src=HLSJS; sc.integrity=HLSJS_SRI;
    sc.crossOrigin='anonymous'; sc.onload=ok; sc.onerror=erro; document.head.append(sc); });
}
async function hdLiga(on, avisar){
  if(hls){ hls.destroy(); hls=null; }
  hdb.classList.toggle('on',on); localStorage.setItem('hd',on?'1':'0');
  if(!on){ vid.hidden=cx.hidden=true; img.hidden=false; img.src='/stream'; return; }
  const falhou=msg=>{ hdLiga(false); if(avisar) alert(msg); else hdb.title=msg; };
  try{ await carregaHlsJs(); }catch(e){ return falhou('Não foi possível carregar o hls.js'); }
  if(!Hls.isSupported()) return falhou('Este navegador não suporta HLS');
  img.src='data:,'; img.hidden=true; vid.hidden=cx.hidden=false;
  hls=new Hls({liveSyncDurationCount:2, manifestLoadingMaxRetry:8, levelLoadingMaxRetry:8});
  hls.on(Hls.Events.ERROR,(ev,d)=>{ if(d.fatal) falhou(d.details==='manifestIncompatibleCodecsError'
    ? 'Este navegador não decodifica H.265' : 'Stream HD interrompido ('+d.details+')'); });
  hls.loadSource('/hd/index.m3u8'); hls.attachMedia(vid); vid.play().catch(()=>{});
  const h=hls; requestAnimationFrame(function desenha(){ if(hls!==h) return; caixasHd(); requestAnimationFrame(desenha); });
}
function caixasHd(){
  const cw=vid.clientWidth, ch=vid.clientHeight;
  if(!cw||!ch) return;
  if(cx.width!==cw || cx.height!==ch){ cx.width=cw; cx.height=ch; }
  const g=cx.getContext('2d'); g.clearRect(0,0,cw,ch);
  const quando=hls.playingDate; if(!quando || !quadro) return;
  const t=quando.getTime()/1000;
  let a=null; for(const x of hdHist){ if(x.ts<=t) a=x; else break; }
  if(!a) return;
  const vw=vid.videoWidth||quadro[0], vh=vid.videoHeight||quadro[1];
  const scale=Math.min(cw/vw, ch/vh);
  const rw=vw*scale, rh=vh*scale;
  const ox=(cw-rw)/2, oy=(ch-rh)/2;
  const sx=rw/quadro[0], sy=rh/quadro[1];
  g.lineWidth=2; g.font='600 12px ui-monospace,SFMono-Regular,Menlo,monospace';
  for(const d of a.dets){
    const [x1,y1,x2,y2]=d.box;
    const rx=ox+x1*sx, ry=oy+y1*sy, bw=(x2-x1)*sx, bh=(y2-y1)*sy;
    const col=COR[d.category]||'#f4f4f5';
    g.strokeStyle=col; g.strokeRect(rx,ry,bw,bh);
    const lbl=`${d.label} ${Math.round(d.confidence*100)}%`;
    const tw=g.measureText(lbl).width+10;
    const ly=Math.max(18,ry);
    g.fillStyle='rgba(9,9,11,.85)'; g.fillRect(rx,ly-18,tw,18);
    g.fillStyle=col; g.fillText(lbl,rx+5,ly-5);
  }
}
hdb.onclick=()=>hdLiga(!hls, true);
setInterval(tick, 1500); tick();
</script></body></html>"""
_LOCAL_BADGE = (f'<span class="local-tag">{html.escape(PAINEL_LOCAL)}</span>'
                if PAINEL_LOCAL else "")
PAGE = PAGE.replace("{{LOCAL}}", _LOCAL_BADGE)


HISTORICO = """<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Histórico · Camera Monitor</title>
<link rel="icon" type="image/svg+xml" href="/favicon.svg"><style>
  :root{
    --bg-app:#09090b;--bg-surface:#111113;--bg-elevated:#18181b;--bg-hover:#222226;
    --border:#222226;--border-strong:#323238;
    --text:#f4f4f5;--text-2:#a1a1aa;--text-3:#71717a;
    --accent:#2563eb;--accent-hover:#1d4ed8;
    --live:#22c55e;--danger:#ef4444;--warn:#f59e0b;
    --cat-pessoa:#f59e0b;--cat-animal:#22c55e;--cat-veiculo:#38bdf8;
    --font-sans:ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
    --font-mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace;
  }
  *,*::before,*::after{box-sizing:border-box}
  body{margin:0;font:13px/1.45 var(--font-sans);background:var(--bg-app);color:var(--text);
       -webkit-font-smoothing:antialiased;color-scheme:dark}
  button,select{font:inherit;color:inherit}
  :focus-visible{outline:2px solid var(--accent);outline-offset:1px}
  *{scrollbar-width:thin;scrollbar-color:#27272a transparent}
  svg.ic{width:15px;height:15px;display:block;flex:none;stroke:currentColor;fill:none;
         stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}

  /* Unified Top Header */
  header{min-height:48px;padding:6px 14px;background:var(--bg-surface);
         border-bottom:1px solid var(--border);display:flex;flex-wrap:wrap;
         gap:10px;align-items:center;position:sticky;top:0;z-index:10}
  .brand{display:flex;align-items:center;gap:8px;min-width:0;text-decoration:none;color:var(--text)}
  .brand-ic{width:24px;height:24px;border-radius:5px;background:var(--bg-elevated);
            border:1px solid var(--border-strong);display:grid;place-items:center;flex:none}
  h1{font-size:14px;font-weight:600;letter-spacing:-.01em;margin:0;white-space:nowrap}
  .local-tag{font:500 11px/1 var(--font-mono);color:var(--text-2);background:var(--bg-elevated);
             border:1px solid var(--border);border-radius:4px;padding:3px 6px;white-space:nowrap}
  .nav-tabs{display:inline-flex;align-items:center;gap:2px;background:var(--bg-app);
            border:1px solid var(--border);border-radius:6px;padding:2px}
  .nav-tab{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:4px;
           border:0;background:transparent;color:var(--text-2);text-decoration:none;
           font-size:12px;font-weight:500;cursor:pointer;transition:background .12s,color .12s;
           white-space:nowrap}
  .nav-tab:hover{color:var(--text);background:var(--bg-elevated)}
  .nav-tab.on{background:var(--bg-elevated);color:var(--text);
              box-shadow:inset 0 0 0 1px var(--border-strong)}

  /* Filter Toolbar */
  .toolbar{padding:8px 14px;background:var(--bg-surface);border-bottom:1px solid var(--border);
           display:flex;flex-wrap:wrap;gap:8px;align-items:center}
  #dia{height:30px;padding:0 10px;border-radius:5px;border:1px solid var(--border-strong);
       background:var(--bg-elevated);color:var(--text);font-size:12px;cursor:pointer;max-width:100%}
  #dia option{background:var(--bg-elevated);color:var(--text)}
  .seg{display:inline-flex;align-items:center;gap:2px;background:var(--bg-app);
       border:1px solid var(--border);border-radius:6px;padding:2px;flex-wrap:wrap}
  .seg button{height:24px;padding:0 9px;border-radius:4px;border:0;background:transparent;
              color:var(--text-2);font-size:12px;font-weight:500;cursor:pointer;
              transition:background .12s,color .12s}
  .seg button:hover{color:var(--text);background:var(--bg-elevated)}
  .seg button.on{background:var(--accent);color:#fff}
  #rev-seg[hidden]{display:none}
  #resumo{margin-left:auto;font:11px/1 var(--font-mono);font-variant-numeric:tabular-nums;
          color:var(--text-2);white-space:nowrap}

  /* Grid Content */
  main{padding:16px 14px 32px;max-width:1680px;margin:auto}
  .dia-hdr{display:flex;align-items:baseline;justify-content:space-between;gap:12px;
           margin:24px 0 10px;padding-bottom:7px;border-bottom:1px solid var(--border)}
  .dia-hdr:first-child{margin-top:0}
  .dia-hdr h2{font-size:13px;font-weight:600;margin:0;color:var(--text);text-transform:capitalize}
  .dia-hdr span{font:11px/1 var(--font-mono);font-variant-numeric:tabular-nums;color:var(--text-2);
                white-space:nowrap}
  .grade{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(240px,calc(50vw - 18px)),1fr));
         gap:10px}
  figure{margin:0;background:var(--bg-surface);border:1px solid var(--border);border-radius:6px;
         overflow:hidden;cursor:pointer;position:relative;transition:border-color .14s}
  figure:hover{border-color:#44444c}
  .media{position:relative;aspect-ratio:16/9;background:#000;overflow:hidden}
  figure img,figure video{display:block;width:100%;height:100%;object-fit:cover;background:#000}
  figcaption{padding:7px 9px;display:flex;gap:6px;justify-content:space-between;align-items:center;
             border-top:1px solid var(--border)}
  .f-time{font:500 12px/1 var(--font-mono);font-variant-numeric:tabular-nums;color:var(--text)}
  .f-right{display:inline-flex;align-items:center;gap:6px;min-width:0}
  .tag{padding:2px 6px;border-radius:4px;font:600 10px/1.2 var(--font-mono);
       border:1px solid var(--border-strong);background:var(--bg-elevated);color:var(--text-2)}
  .tag.pessoa{color:#fde68a;border-color:rgba(245,158,11,.35);background:rgba(245,158,11,.12)}
  .tag.animal{color:#bbf7d0;border-color:rgba(34,197,94,.35);background:rgba(34,197,94,.12)}
  .tag.veiculo{color:#bae6fd;border-color:rgba(56,189,248,.35);background:rgba(56,189,248,.12)}
  .n{position:absolute;top:6px;right:6px;background:rgba(9,9,11,.86);border:1px solid var(--border-strong);
     border-radius:4px;padding:2px 6px;font:500 11px/1.2 var(--font-mono);
     font-variant-numeric:tabular-nums;color:var(--text)}
  .vbadge{position:absolute;top:6px;left:6px;display:inline-flex;align-items:center;gap:4px;
          background:rgba(37,99,235,.92);color:#fff;border-radius:4px;padding:2px 6px;
          font:600 10px/1.2 var(--font-mono)}
  .play{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);width:40px;height:40px;
        border-radius:50%;background:rgba(9,9,11,.78);border:1px solid rgba(255,255,255,.24);
        color:#fff;display:grid;place-items:center;pointer-events:none;transition:background .12s,transform .12s}
  figure:hover .play{background:rgba(37,99,235,.92);border-color:transparent;transform:translate(-50%,-50%) scale(1.06)}
  .rot{font:600 11px/1 var(--font-mono)}
  .rot.falso{color:#f87171}.rot.real{color:#4ade80}
  figure.falso .media img{opacity:.42}
  #vazio{color:var(--text-3);text-align:center;padding:48px 16px;font-size:13px}
  #mais{display:block;margin:24px auto 0;height:34px;padding:0 16px;border-radius:5px;
        border:1px solid var(--border-strong);background:var(--bg-elevated);color:var(--text);
        font-size:12px;font-weight:500;cursor:pointer}
  #mais:hover{background:var(--bg-hover)}

  /* Modals */
  .btn{display:inline-flex;align-items:center;justify-content:center;gap:6px;height:32px;
       padding:0 11px;border-radius:5px;border:1px solid var(--border-strong);
       background:var(--bg-elevated);color:var(--text);font-size:12px;font-weight:500;
       text-decoration:none;cursor:pointer;transition:background .12s,border-color .12s;white-space:nowrap}
  .btn:hover{background:var(--bg-hover);border-color:#44444c}
  .btn-icon{width:32px;padding:0}
  .btn-primary{background:var(--accent);border-color:var(--accent);color:#fff}
  .btn-primary:hover{background:var(--accent-hover);border-color:var(--accent-hover)}
  #zoom,#vzoom{position:fixed;inset:0;background:rgba(9,9,11,.95);display:flex;flex-direction:column;
               align-items:center;justify-content:center;gap:10px;z-index:20;padding:12px}
  #zoom[hidden],#vzoom[hidden]{display:none}
  .m-bar{width:min(1060px,96vw);display:flex;flex-wrap:wrap;gap:8px;align-items:center;
         padding:8px 12px;background:var(--bg-surface);border:1px solid var(--border);border-radius:6px}
  .m-leg{font:500 12px var(--font-mono);font-variant-numeric:tabular-nums;color:var(--text);margin-right:auto}
  .m-stage{position:relative;display:flex;align-items:center;justify-content:center;
           max-width:min(1060px,96vw)}
  #zoom .m-stage img,#vzoom .m-stage video{max-width:min(1060px,96vw);max-height:66vh;border-radius:6px;
                                           border:1px solid var(--border);background:#000;display:block}
  .nav-arrow{position:absolute;top:50%;transform:translateY(-50%);width:36px;height:54px;
             border-radius:5px;border:1px solid rgba(255,255,255,.16);background:rgba(17,17,19,.8);
             color:var(--text);display:grid;place-items:center;cursor:pointer}
  .nav-arrow:hover{background:rgba(24,24,27,.95);border-color:rgba(255,255,255,.32)}
  .nav-arrow.prev{left:10px}.nav-arrow.next{right:10px}
  .nav-arrow[hidden]{display:none}

  #strip{display:flex;gap:6px;max-width:min(1060px,96vw);overflow-x:auto;padding:2px}
  #strip:empty{display:none}
  #strip button{padding:0;border:2px solid var(--border);border-radius:4px;overflow:hidden;
                background:#000;cursor:pointer;flex:none;width:72px;aspect-ratio:16/9;opacity:.6;
                transition:opacity .12s,border-color .12s}
  #strip button:hover{opacity:.9}
  #strip button.on{border-color:var(--accent);opacity:1}
  #strip img{display:block;width:100%;height:100%;object-fit:cover}

  .m-foot{width:min(1060px,96vw);display:flex;flex-wrap:wrap;gap:8px;align-items:center;
          justify-content:center;padding:8px 12px;background:var(--bg-surface);
          border:1px solid var(--border);border-radius:6px}
  .m-foot .lbl{font-size:12px;color:var(--text-2)}
  #real.on{background:#15803d;border-color:#22c55e;color:#fff}
  #falso.on{background:#b91c1c;border-color:#ef4444;color:#fff}
  .kbd-hint{margin-left:auto;font:11px var(--font-mono);color:var(--text-3)}
  #verro{color:#fcd34d;font-size:12px;text-align:center;max-width:540px}

  @media(max-width:600px){
    header,.toolbar{padding:8px 10px;gap:8px}
    main{padding:12px 10px 28px}
    .grade{gap:8px}
    #dia{width:100%}
    #resumo{margin-left:0;width:100%}
    .kbd-hint{display:none}
    .local-tag{display:none}
    figcaption{padding:6px 7px}
    .f-time{font-size:11px}
  }
  @media(max-width:480px){
    .nav-tabs{width:100%}
    .nav-tab{flex:1;justify-content:center;padding:6px 6px}
    .seg{width:100%}
    .seg button{flex:1}
  }
</style></head><body>
<header>
  <a class="brand" href="/">
    <span class="brand-ic" aria-hidden="true"><svg class="ic" viewBox="0 0 24 24"><path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/><circle cx="12" cy="13" r="3"/></svg></span>
    <h1>Camera Monitor</h1>{{LOCAL}}
  </a>
  <nav class="nav-tabs" aria-label="Navegação principal">
    <a class="nav-tab" href="/">Ao vivo</a>
    <button class="nav-tab aba on" data-aba="fotos">Histórico</button>
    <button class="nav-tab aba" data-aba="videos">Vídeos</button>
  </nav>
</header>
<div class="toolbar">
  <select id="dia" aria-label="Filtrar por dia" title="Filtrar por dia"></select>
  <div class="seg" role="group" aria-label="Categoria">
    <button class="cat on" data-c="">Todas</button>
    <button class="cat" data-c="pessoa">Pessoa</button>
    <button class="cat" data-c="animal">Animal</button>
    <button class="cat" data-c="veiculo">Carro</button>
  </div>
  <div id="rev-seg" class="seg" role="group" aria-label="Revisão">
    <button class="rev on" data-r="">Todos</button>
    <button class="rev" data-r="none">Sem rótulo</button>
    <button class="rev" data-r="real">Certos</button>
    <button class="rev" data-r="falso">Falsos</button>
  </div>
  <span id="resumo"></span>
</div>
<main id="lista"></main>
<div id="zoom" hidden>
  <div class="m-bar">
    <span id="leg" class="m-leg"></span>
    <button id="vervid" class="btn btn-primary" hidden title="Assistir gravação de 10s desta visita">Assistir vídeo 10s</button>
    <a id="abrir" class="btn" target="_blank">Abrir original</a>
    <button id="fechar" class="btn btn-icon" title="Fechar (Esc)" aria-label="Fechar"><svg class="ic" viewBox="0 0 24 24"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg></button>
  </div>
  <div class="m-stage">
    <button id="ant" class="nav-arrow prev" title="Foto anterior (←)" aria-label="Anterior"><svg class="ic" viewBox="0 0 24 24"><polyline points="15 18 9 12 15 6"/></svg></button>
    <img alt="Foto do alerta">
    <button id="prox" class="nav-arrow next" title="Próxima foto (→)" aria-label="Próxima"><svg class="ic" viewBox="0 0 24 24"><polyline points="9 18 15 12 9 6"/></svg></button>
  </div>
  <div id="strip" aria-label="Fotos da visita"></div>
  <div class="m-foot">
    <span class="lbl">Classificar visita:</span>
    <button id="real" class="btn" title="Alerta certo (C)">✓ Alerta certo</button>
    <button id="falso" class="btn" title="Falso alarme (F)">✕ Falso alarme</button>
    <span class="kbd-hint">←/→ navegar · C certo · F falso · Esc fechar</span>
  </div>
</div>
<div id="vzoom" hidden>
  <div class="m-bar">
    <span id="vleg" class="m-leg"></span>
    <button id="verfoto" class="btn" hidden>Ver fotos da visita</button>
    <a id="vabrir" class="btn" target="_blank" download>Baixar MP4</a>
    <button id="vfechar" class="btn btn-icon" title="Fechar (Esc)" aria-label="Fechar"><svg class="ic" viewBox="0 0 24 24"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg></button>
  </div>
  <div class="m-stage">
    <button id="vant" class="nav-arrow prev" title="Vídeo anterior (←)" aria-label="Anterior"><svg class="ic" viewBox="0 0 24 24"><polyline points="15 18 9 12 15 6"/></svg></button>
    <video id="vplayer" controls playsinline></video>
    <button id="vprox" class="nav-arrow next" title="Próximo vídeo (→)" aria-label="Próximo"><svg class="ic" viewBox="0 0 24 24"><polyline points="9 18 15 12 9 6"/></svg></button>
  </div>
  <div id="verro" hidden>Este navegador não conseguiu decodificar o clipe. Tente Chrome, Edge ou Safari, ou baixe o vídeo.</div>
</div>
<script>
// Fotos: um card por visita (as fotos seguidas da mesma pessoa/bicho/carro).
// Vídeos: um card por clipe de 10s gravado no alerta, com poster da foto.
const NOMES={pessoa:'Pessoa',animal:'Animal',veiculo:'Carro'}, LOTE=120;
const ROT={real:'✓',falso:'✕'};
const IC_PLAY='<svg class="ic" style="width:10px;height:10px;fill:currentColor;stroke:none" viewBox="0 0 24 24"><polygon points="6 4 20 12 6 20 6 4"/></svg>';
const IC_PLAY_LG='<svg class="ic" style="width:16px;height:16px;fill:currentColor;stroke:none;margin-left:2px" viewBox="0 0 24 24"><polygon points="6 4 20 12 6 20 6 4"/></svg>';
let aba=(location.pathname==='/videos'||new URLSearchParams(location.search).get('aba')==='videos')?'videos':'fotos';
let todas=[], vistas=[], cards=[], todosVids=[], vidsVistos=[], mostrando=0, cat='', rev='', aberta=-1, vAberta=-1;
const $=id=>document.getElementById(id), lista=$('lista'), selDia=$('dia'), vplayer=$('vplayer'),
      resumo=$('resumo'), revSeg=$('rev-seg'), strip=$('strip');
const fmtDia=d=>new Date(d+'T12:00').toLocaleDateString('pt-BR',{weekday:'long',day:'2-digit',month:'2-digit',year:'numeric'});
const fmtBytes=b=>!b?'':b>=1048576?(b/1048576).toFixed(1)+' MB':Math.max(1,Math.round(b/1024))+' KB';
const daVisita=v=>todas.filter(f=>f.visita===v);

function atualizaAbas(){
  document.querySelectorAll('.aba').forEach(b=>b.classList.toggle('on',b.dataset.aba===aba));
  document.title=(aba==='videos'?'Vídeos':'Histórico')+' · Camera Monitor';
  revSeg.hidden=aba==='videos';
  const prev=selDia.value;
  const fonte=aba==='videos'?todosVids:todas;
  const rot=aba==='videos'?'vídeos':'fotos';
  const dias={}; fonte.forEach(x=>dias[x.dia]=(dias[x.dia]||0)+1);
  selDia.innerHTML=`<option value="">Todos os dias (${fonte.length} ${rot})</option>`+
    Object.keys(dias).sort().reverse().map(d=>`<option value="${d}">${fmtDia(d)} (${dias[d]})</option>`).join('');
  if(prev && dias[prev]) selDia.value=prev;
}
async function carregar(){
  const [rf, rv]=await Promise.all([fetch('/historico.json'), fetch('/videos.json')]);
  todas=await rf.json(); todosVids=await rv.json();
  atualizaAbas();
  filtrar();
  const v=new URLSearchParams(location.search).get('visita');
  if(v && aba==='fotos'){ const i=vistas.findIndex(f=>f.visita===v); if(i>=0) abrir(i); }
}
function passaRev(f){
  if(!rev) return true;
  if(rev==='none') return !f.rotulo;
  return f.rotulo===rev;
}
function filtrar(){
  mostrando=0; lista.innerHTML='';
  if(aba==='videos'){
    vidsVistos=todosVids.filter(v=>(!selDia.value||v.dia===selDia.value)&&(!cat||v.cat===cat));
    const totalB=vidsVistos.reduce((a,v)=>a+(v.tamanho||0),0);
    resumo.textContent=`${vidsVistos.length} clipe${vidsVistos.length===1?'':'s'}`+(totalB?` · ${fmtBytes(totalB)}`:'');
    maisVideos();
  }else{
    vistas=todas.filter(f=>(!selDia.value||f.dia===selDia.value)&&(!cat||f.cat===cat)&&passaRev(f));
    cards=vistas.map((f,i)=>i).filter(i=>i===0||vistas[i-1].visita!==vistas[i].visita);
    resumo.textContent=`${cards.length} visita${cards.length===1?'':'s'} · ${vistas.length} foto${vistas.length===1?'':'s'}`;
    mais();
  }
}
function card(k){
  const i=cards[k], n=(cards[k+1]??vistas.length)-i, f=vistas[i], ult=vistas[i+n-1], r=f.rotulo;
  const hora=n>1&&ult.hora.slice(0,5)!==f.hora.slice(0,5)?`${f.hora.slice(0,5)}–${ult.hora.slice(0,5)}`:f.hora;
  const vid=vistas.slice(i,i+n).find(x=>x.video)?.video;
  return `<figure data-i="${i}" data-v="${f.visita}" class="${r||''}">
    <div class="media"><img src="/fotos/${f.photo}" loading="lazy" alt="">
      ${vid?`<span class="vbadge">${IC_PLAY}10s</span>`:''}
      ${n>1?`<span class="n">${n} fotos</span>`:''}
    </div>
    <figcaption><span class="f-time">${hora}</span><span class="f-right"><span class="rot ${r||''}" title="${r==='real'?'Alerta certo':r==='falso'?'Falso alarme':''}">${r?ROT[r]:''}</span><span class="tag ${f.cat}">${NOMES[f.cat]}</span></span></figcaption></figure>`;
}
function cardVideo(k){
  const v=vidsVistos[k], tam=fmtBytes(v.tamanho);
  const midia=v.photo
    ? `<img src="/fotos/${v.photo}" loading="lazy" alt="">`
    : `<video src="/videos/${v.video}#t=0.5" preload="metadata" muted playsinline></video>`;
  return `<figure data-vi="${k}">
    <div class="media">${midia}<span class="play">${IC_PLAY_LG}</span>${tam?`<span class="n">${tam}</span>`:''}</div>
    <figcaption><span class="f-time">${v.hora}</span><span class="f-right"><span class="tag ${v.cat}">${NOMES[v.cat]}</span></span></figcaption></figure>`;
}
function mais(){
  $('mais')?.remove();
  if(!cards.length){ lista.innerHTML='<p id="vazio">Nenhuma foto encontrada para este filtro.</p>'; return; }
  const fim=Math.min(cards.length,mostrando+LOTE);
  for(let k=mostrando;k<fim;k++){
    const dia=vistas[cards[k]].dia;
    let g=lista.lastElementChild;
    if(!g||g.dataset.dia!==dia){
      const nv=cards.filter(i=>vistas[i].dia===dia).length, nf=vistas.filter(f=>f.dia===dia).length;
      lista.insertAdjacentHTML('beforeend',`<div class="dia-hdr"><h2>${fmtDia(dia)}</h2><span>${nv} visita${nv>1?'s':''}${nf>nv?` · ${nf} fotos`:''}</span></div><div class="grade" data-dia="${dia}"></div>`);
      g=lista.lastElementChild;
    }
    g.insertAdjacentHTML('beforeend',card(k));
  }
  mostrando=fim;
  if(mostrando<cards.length)
    lista.insertAdjacentHTML('beforeend',`<button id="mais">Carregar mais (${cards.length-mostrando} visitas restantes)</button>`);
}
function maisVideos(){
  $('mais')?.remove();
  if(!vidsVistos.length){ lista.innerHTML='<p id="vazio">Nenhum vídeo gravado para este filtro.</p>'; return; }
  const fim=Math.min(vidsVistos.length,mostrando+LOTE);
  for(let k=mostrando;k<fim;k++){
    const dia=vidsVistos[k].dia;
    let g=lista.lastElementChild;
    if(!g||g.dataset.dia!==dia){
      const nv=vidsVistos.filter(v=>v.dia===dia).length;
      lista.insertAdjacentHTML('beforeend',`<div class="dia-hdr"><h2>${fmtDia(dia)}</h2><span>${nv} clipe${nv>1?'s':''}</span></div><div class="grade" data-dia="${dia}"></div>`);
      g=lista.lastElementChild;
    }
    g.insertAdjacentHTML('beforeend',cardVideo(k));
  }
  mostrando=fim;
  if(mostrando<vidsVistos.length)
    lista.insertAdjacentHTML('beforeend',`<button id="mais">Carregar mais (${vidsVistos.length-mostrando} clipes restantes)</button>`);
}
lista.onclick=e=>{
  if(e.target.id==='mais') return aba==='videos'?maisVideos():mais();
  const fig=e.target.closest('figure'); if(!fig) return;
  if(fig.dataset.vi!==undefined) abrirVideo(+fig.dataset.vi);
  else abrir(+fig.dataset.i);
};
function abrir(i){
  if(i<0||i>=vistas.length) return;
  fecharVideo();
  aberta=i; const f=vistas[i], z=$('zoom'), vs=vistas.filter(x=>x.visita===f.visita);
  z.querySelector('.m-stage img').src='/fotos/'+f.photo; $('abrir').href='/fotos/'+f.photo;
  $('leg').textContent=`${fmtDia(f.dia)} · ${f.hora} · ${NOMES[f.cat]}`+
    (vs.length>1?` · foto ${vs.indexOf(f)+1}/${vs.length}`:'');
  $('ant').hidden=i<=0; $('prox').hidden=i>=vistas.length-1;
  $('real').classList.toggle('on',f.rotulo==='real'); $('falso').classList.toggle('on',f.rotulo==='falso');
  const vid=f.video||vs.find(x=>x.video)?.video;
  const bv=$('vervid'); bv.hidden=!vid; bv.dataset.v=vid||'';
  if(vs.length>1){
    strip.innerHTML=vs.map(x=>{
      const idx=vistas.indexOf(x);
      return `<button data-si="${idx}" class="${idx===i?'on':''}" title="${x.hora}"><img src="/fotos/${x.photo}" loading="lazy" alt=""></button>`;
    }).join('');
  }else strip.innerHTML='';
  z.hidden=false;
}
strip.onclick=e=>{ const b=e.target.closest('button'); if(b) abrir(+b.dataset.si); };

function abrirVideoObj(v, idx){
  fechar();
  vAberta=idx;
  $('verro').hidden=true;
  const u='/videos/'+encodeURIComponent(v.video);
  vplayer.src=u; $('vabrir').href=u; $('vabrir').download=v.video;
  const tam=fmtBytes(v.tamanho);
  $('vleg').textContent=`${fmtDia(v.dia)} · ${v.hora} · ${NOMES[v.cat]}`+(tam?` · ${tam}`:'');
  $('vant').hidden=idx<=0; $('vprox').hidden=idx<0||idx>=vidsVistos.length-1;
  const bf=$('verfoto'); bf.hidden=!v.photo; bf.dataset.visita=v.visita||'';
  $('vzoom').hidden=false;
  vplayer.play().catch(()=>{});
}
function abrirVideo(i){
  if(i<0||i>=vidsVistos.length) return;
  abrirVideoObj(vidsVistos[i], i);
}
async function rotular(r){
  if(aberta<0) return;
  const v=vistas[aberta].visita, fotos=daVisita(v);
  if(fotos[0].rotulo===r) r=null;
  const resp=await fetch('/rotulos',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({fotos:fotos.map(f=>f.photo),rotulo:r})});
  if(!resp.ok){ alert(await resp.text()); return; }
  fotos.forEach(f=>f.rotulo=r);
  const fig=lista.querySelector(`figure[data-v="${CSS.escape(v)}"]`);
  if(fig){ fig.className=r||''; const s=fig.querySelector('.rot'); s.className='rot '+(r||''); s.textContent=r?ROT[r]:''; }
  abrir(aberta);
}
const fechar=()=>{ $('zoom').hidden=true; aberta=-1; };
const fecharVideo=()=>{ vplayer.pause(); vplayer.removeAttribute('src'); vplayer.load(); $('vzoom').hidden=true; vAberta=-1; };
vplayer.onerror=()=>{ if(vplayer.getAttribute('src')) $('verro').hidden=false; };
$('ant').onclick=()=>abrir(aberta-1); $('prox').onclick=()=>abrir(aberta+1); $('fechar').onclick=fechar;
$('vant').onclick=()=>abrirVideo(vAberta-1); $('vprox').onclick=()=>abrirVideo(vAberta+1); $('vfechar').onclick=fecharVideo;
$('real').onclick=()=>rotular('real'); $('falso').onclick=()=>rotular('falso');
$('vervid').onclick=()=>{
  const nome=$('vervid').dataset.v; if(!nome) return;
  const idx=todosVids.findIndex(x=>x.video===nome);
  if(idx>=0){ abrirVideoObj(todosVids[idx], -1); }
  else if(aberta>=0){ const f=vistas[aberta]; abrirVideoObj({video:nome,dia:f.dia,hora:f.hora,cat:f.cat,visita:f.visita,photo:f.photo,tamanho:0}, -1); }
};
$('verfoto').onclick=()=>{
  const vis=$('verfoto').dataset.visita; if(!vis) return;
  fecharVideo(); aba='fotos'; history.replaceState(null,'','/historico'); atualizaAbas(); filtrar();
  const i=vistas.findIndex(f=>f.visita===vis); if(i>=0) abrir(i);
};
$('zoom').onclick=e=>{ if(e.target.id==='zoom') fechar(); };
$('vzoom').onclick=e=>{ if(e.target.id==='vzoom') fecharVideo(); };
document.onkeydown=e=>{
  if(!$('vzoom').hidden){
    if(e.key==='Escape') fecharVideo();
    else if(e.key==='ArrowLeft'&&vAberta>0) abrirVideo(vAberta-1);
    else if(e.key==='ArrowRight'&&vAberta>=0&&vAberta<vidsVistos.length-1) abrirVideo(vAberta+1);
    return;
  }
  if(aberta<0) return;
  if(e.key==='Escape') fechar();
  else if(e.key==='ArrowLeft') abrir(aberta-1);
  else if(e.key==='ArrowRight') abrir(aberta+1);
  else if(e.key==='c'||e.key==='C') rotular('real');
  else if(e.key==='f'||e.key==='F') rotular('falso');
};
selDia.onchange=filtrar;
document.querySelectorAll('.cat').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('.cat').forEach(x=>x.classList.toggle('on',x===b)); cat=b.dataset.c; filtrar(); });
document.querySelectorAll('.rev').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('.rev').forEach(x=>x.classList.toggle('on',x===b)); rev=b.dataset.r; filtrar(); });
document.querySelectorAll('.aba').forEach(b=>b.onclick=()=>{
  if(aba===b.dataset.aba) return;
  aba=b.dataset.aba; history.replaceState(null,'',aba==='videos'?'/videos':'/historico');
  atualizaAbas(); filtrar();
});
carregar();
</script></body></html>"""
HISTORICO = HISTORICO.replace("{{LOCAL}}", _LOCAL_BADGE)


def _selfcheck():
    global tracked
    tracked = []
    car = {"box": [0, 60, 830, 540], "category": "animal", "label": "Pássaro"}
    cat = {"box": [900, 700, 1000, 800], "category": "animal", "label": "Gato"}
    assert drop_static([car], now=0) == [car]            # novo: passa
    assert drop_static([car], now=STATIC_AFTER_S + 1) == []  # parado: cai
    assert drop_static([car, cat], now=STATIC_AFTER_S + 2) == [cat]  # gato novo passa
    assert drop_static([], now=STATIC_AFTER_S + 3) == []             # carro oscilou
    assert drop_static([car], now=STATIC_AFTER_S + 10) == []         # continua parado
    tracked = []
    global parados
    # caixas dos alertas da Echo (640x360), em fração do quadro
    px = lambda y1, y2: [0, y1 * 360, 100, y2 * 360]
    for y1, y2, c in ((0.02, 0.46, 0.42), (0.11, 0.44, 0.25), (0.21, 0.56, 0.36)):
        assert pessoa_ignorada(px(y1, y2), c, 360, 360) == "longe, na rua"
    for y1, y2, c in ((0.01, 0.99, 0.25), (0.02, 1.00, 0.39),
                      (0.02, 1.00, PESSOA_ALTA_MIN - 0.01)):
        assert pessoa_ignorada(px(y1, y2), c, 360, 360) == "do topo ao pé, chuva na lente"
    for y1, y2, c in ((0.16, 0.86, 0.35), (0.65, 1.00, 0.27), (0.24, 0.98, 0.31),
                      (0.01, 0.93, 0.56),     # corpo inteiro no portão, outubro
                      (0.00, 1.00, 0.85)):    # colado na câmera
        assert pessoa_ignorada(px(y1, y2), c, 360, 360) is None
    assert pessoa_ignorada(px(0.3, 0.5), 0.4, 360, 180) is None      # recorte cortou os pés
    parados, parados_inicio[0] = [], True
    gar = {"box": [100, 400, 900, 1080], "label": "Carro"}
    rua = lambda x: {"box": [x, 200, x + 400, 450], "label": "Carro"}
    assert vigia_carros([gar], now=1000) == []                       # já estava ao subir
    assert vigia_carros([gar], now=1100) == []                       # avisado, não repete
    assert vigia_carros([], now=1500) == [] and parados == []        # saiu: esquece
    assert vigia_carros([gar], now=2000) == []                       # chegou
    assert vigia_carros([gar], now=2010) == []
    ev = vigia_carros([dict(gar, box=[110, 410, 910, 1080])], now=2021)  # balançou
    assert ev[0]["title"] == "Carro parado!" and "Carro parado" in ev[0]["msg"]
    assert vigia_carros([gar], now=2031) == []                       # parado: uma vez só
    for i, x in enumerate(range(0, 1600, 150)):                      # passando na rua
        assert vigia_carros([gar, rua(x)], now=2040 + i) == []
    assert vigia_carros([gar, rua(500)], now=2100) == []             # parou na rua
    assert vigia_carros([gar, rua(510)], now=2110) == []
    assert vigia_carros([gar, rua(505)], now=2121)                   # outro carro: avisa
    parados = []
    assert vigia_carros([gar], now=3000) == []
    assert vigia_carros([gar], now=3025) == []                       # 2 vistas só
    assert vigia_carros([gar], now=3070) == []                       # sumiu 45 s: recomeça
    assert vigia_carros([gar], now=3080) == [] and vigia_carros([gar], now=3091)
    parados, parados_inicio[0] = [], True
    y4m = io.BytesIO(b"YUV4MPEG2 W4 H2 F8:1 Ip A1:1 C420jpeg\n"
                     + (b"FRAME\n" + bytes(12)) * 2 + b"FRAME\n" + bytes(5))
    assert [f.shape for f in y4m_frames(y4m)] == [(3, 4), (3, 4)]  # truncado cai
    q = queue.Queue(maxsize=1)
    for i in range(5):                                               # consumidor lento
        put_newest(q, i)
    assert q.get_nowait() == 4 and q.empty()                         # só o mais novo
    still = np.full((360, 640, 3), 90, np.uint8)
    walk = still.copy()
    walk[150:250, 300:340] = 240                                     # alguém entrou
    assert moved(None, motion_thumb(still))
    assert not moved(motion_thumb(still), motion_thumb(still))
    assert moved(motion_thumb(still), motion_thumb(walk))
    chuva = still.copy()
    for y, x in np.random.default_rng(2).integers(0, (356, 636), (300, 2)):
        chuva[y:y + 4, x:x + 2] = 250                                # pingos espalhados
    assert not moved(motion_thumb(still), motion_thumb(chuva))
    # I420 cru do FFmpeg: a miniatura sai do Y e bate com a do quadro convertido
    cor = cv2.GaussianBlur(np.random.default_rng(3).integers(0, 256, (360, 640, 3), np.uint8),
                           (0, 0), 4)                                # cena colorida
    for f in (still, walk, chuva, cor):
        yuv = cv2.cvtColor(f, cv2.COLOR_BGR2YUV_I420)
        assert tamanho(yuv) == (640, 360) and bgr(yuv).shape == f.shape
        assert cv2.absdiff(motion_thumb(yuv), motion_thumb(bgr(yuv))).max() <= 2
    i420 = lambda f: cv2.cvtColor(f, cv2.COLOR_BGR2YUV_I420)
    assert moved(motion_thumb(i420(still)), motion_thumb(i420(walk)))
    assert not moved(motion_thumb(i420(still)), motion_thumb(i420(chuva)))
    assert bgr(still) is still and tamanho(still) == (640, 360) and bgr(None) is None
    big = np.random.default_rng(1).random((400, 700)).astype(np.float32)
    big = cv2.GaussianBlur(big, (0, 0), 3)
    ref = big[50:230, 100:420]                                       # posição salva
    ex, ey, conf = falta_andar(ref, big[50:230, 120:440])            # câmera 20px à direita
    assert abs(ex + 20) < 1 and abs(ey) < 1 and conf > 0.3 and rumo(ex, ey) == "esquerda"
    ex, ey, _ = falta_andar(ref, big[60:240, 100:420])               # 10px abaixo
    assert abs(ey - 10) < 1 and rumo(ex, ey) == "cima"
    assert rumo(*falta_andar(ref, ref)[:2]) is None                  # já está lá
    saude.update(ultimo_quadro=1000.0, sem_video=False, aviso_reinicio=0.0)
    saude["reinicios"].clear()
    assert checar_saude(1030) == []                                  # vídeo em dia
    assert checar_saude(1061)[0][0] == "Câmera sem imagem"           # parou: avisa
    assert checar_saude(1200) == []                                  # uma vez só
    saude["ultimo_quadro"] = 1210.0
    assert checar_saude(1211)[0][0] == "Câmera voltou"
    saude["reinicios"].extend([5000, 5100, 5200])
    assert checar_saude(5201)[-1][0] == "Vídeo instável"
    assert checar_saude(5300) == []                                  # no máx. 1/hora
    assert ALAW[0x55] == -8 and ALAW[0xD5] == 8 and ALAW[0x2A] == -32256 and ALAW[0xAA] == 32256
    assert isinstance(inferir(np.full((360, 640, 3), 90, np.uint8)), list)  # modelo carrega e roda
    assert descartar("pessoa", 0.2, [0, 200, 50, 350], 640, 360, 360) == "abaixo do limiar"
    assert descartar("pessoa", 0.4, [0, 200, 50, 350], 640, 360, 360) is None
    # visitas: um push por visita, mais fotos sem push, visita nova depois de sumir
    streaks.clear()
    visitas.clear()
    p = [{"category": "pessoa", "label": "Pessoa"}]
    ev = maybe_notify(p, now=1000)
    assert len(ev) == 1 and ev[0]["nova"] and ev[0]["visita"].endswith("_pessoa")
    assert maybe_notify(p, now=1010) == []                           # foto recente
    ev2 = maybe_notify(p, now=1021)
    assert ev2 and not ev2[0]["nova"] and ev2[0]["visita"] == ev[0]["visita"]
    assert maybe_notify([], now=1050) == []
    assert maybe_notify(p, now=1100)[0]["nova"] is False             # sumiu 79 s: a mesma
    assert maybe_notify(p, now=1100 + VISITA_FIM_S + 1)[0]["nova"]   # sumiu mais: nova
    a = [{"category": "animal", "label": "Gato"}]
    assert maybe_notify(a, now=5000) == [] and maybe_notify(a, now=5001) == []
    assert maybe_notify(a, now=5002)[0]["nova"]                      # 3 seguidas
    streaks.clear()
    visitas.clear()
    # em casa: no horário, sem push (o horário pode virar a meia-noite)
    salvo = dict(modo)
    hm = lambda s: time.mktime(time.strptime("2026-11-09 " + s, "%Y-%m-%d %H:%M"))
    modo.update(modo="horario", inicio="22:00", fim="07:00")
    assert not push_ligado(hm("23:30")) and not push_ligado(hm("06:59"))
    assert push_ligado(hm("07:00")) and push_ligado(hm("12:00"))
    modo.update(inicio="08:00", fim="18:00")
    assert not push_ligado(hm("08:00")) and push_ligado(hm("18:00")) and push_ligado(hm("03:00"))
    modo.update(modo="em_casa")
    assert not push_ligado(hm("03:00"))
    modo.update(modo="armado")
    assert push_ligado(hm("23:30"))
    modo.update(salvo)
    assert modo_valido({"modo": "horario", "inicio": "25:00"}) is None
    assert modo_valido({"modo": "x"}) is None and modo_valido(None) is None
    assert modo_valido({"modo": "em_casa"})["fim"] == modo["fim"]
    # heartbeat: a cada HEARTBEAT_S, e nada sem vídeo
    global HEARTBEAT_URL
    url_antes, HEARTBEAT_URL = HEARTBEAT_URL, "http://exemplo.invalid/ping"
    saude.update(sem_video=False, ultimo_ping=0.0)
    assert heartbeat_devido(10000) and not heartbeat_devido(10100)
    assert heartbeat_devido(10000 + HEARTBEAT_S)
    saude["sem_video"] = True
    assert not heartbeat_devido(20000)
    saude.update(sem_video=False, ultimo_ping=0.0)
    HEARTBEAT_URL = url_antes
    # ntfy: token só quando definido (ntfy.sh público segue sem login)
    global NTFY_TOKEN
    token_antes, NTFY_TOKEN = NTFY_TOKEN, ""
    cab = ntfy_headers("Teste", "msg", b"jpg")
    assert "Authorization" not in cab and cab["Filename"] == "foto.jpg"
    NTFY_TOKEN = "tk_teste"
    assert ntfy_headers("Teste", "msg")["Authorization"] == "Bearer tk_teste"
    NTFY_TOKEN = token_antes
    # CSRF: o que muda algo só vale pedido da própria página (ou de curl)
    for metodo, cab, caminho, recusa in (
            ("POST", {"Sec-Fetch-Site": "cross-site"}, "/ptz/esquerda", True),
            ("POST", {"Sec-Fetch-Site": "same-site"}, "/ptz/esquerda", True),
            ("POST", {"Sec-Fetch-Site": "same-origin"}, "/ptz/esquerda", False),
            ("DELETE", {}, "/posicoes/portao", False),                   # curl
            ("POST", {"Origin": "https://mal.example"}, "/modo", True),  # sem Sec-Fetch-*
            ("POST", {"Origin": "http://localhost"}, "/modo", False),
            ("GET", {"Sec-Fetch-Site": "cross-site"}, "/test", True),
            ("GET", {"Sec-Fetch-Site": "cross-site"}, "/fotos/a.jpg", False),
            ("GET", {"Sec-Fetch-Site": "cross-site"}, "/videos/a.mp4", False)):
        with app.test_request_context(caminho, method=metodo, headers=cab):
            assert outro_site() is recusa, (metodo, cab, caminho)
    # R2: assinatura presign, parser de ListObjectsV2 e pareamento foto/vídeo
    u = r2_presign("fotos/20261202_120000_pessoa.jpg", expires=300,
                   now=datetime.datetime(2026, 12, 2, 12, 0, 0, tzinfo=datetime.timezone.utc),
                   bucket="cam", host="acc.r2.cloudflarestorage.com",
                   access_key="AK", secret_key="SK")
    assert u.startswith("https://acc.r2.cloudflarestorage.com/cam/fotos/20261202_120000_pessoa.jpg?")
    assert "X-Amz-Expires=300" in u and "X-Amz-Signature=" in u
    xml_demo = (b'<?xml version="1.0" encoding="UTF-8"?>'
                b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                b'<IsTruncated>true</IsTruncated><NextContinuationToken>tok1</NextContinuationToken>'
                b'<Contents><Key>fotos/20261202_120000_pessoa.jpg</Key><Size>42000</Size></Contents>'
                b'</ListBucketResult>')
    itens_xml, nxt = _r2_parse_list(xml_demo)
    assert itens_xml == [("fotos/20261202_120000_pessoa.jpg", 42000)] and nxt == "tok1"
    h_demo = historico(
        fotos_nomes=["20261202_120000_pessoa.jpg", "20261202_120025_pessoa.jpg"],
        videos_map={"20261202_120000_pessoa.mp4": 150000})
    assert len(h_demo) == 2 and all(x["video"] == "20261202_120000_pessoa.mp4" for x in h_demo)
    v_demo = videos_lista(
        fotos_nomes=["20261202_120000_pessoa.jpg"],
        videos_map={"20261202_120000_pessoa.mp4": 150000, "20261202_120500_veiculo.mp4": 90000})
    assert [v["video"] for v in v_demo] == ["20261202_120500_veiculo.mp4", "20261202_120000_pessoa.mp4"]
    assert v_demo[0]["photo"] is None and v_demo[1]["photo"] == "20261202_120000_pessoa.jpg"
    # FPS real e integridade das páginas/ícone
    frame_times.clear()
    assert _fps_real(100.0) == 0.0
    frame_times.extend([99.0, 99.125, 99.25, 99.375, 99.5])
    assert abs(_fps_real(99.6) - 8.0) < 0.1 and _fps_real(105.0) == 0.0
    frame_times.clear()
    assert "<svg" in FAVICON and 'id="painel"' in PAGE and 'id="lista"' in HISTORICO


def start_capture_worker():
    """Inicia a captura uma vez, tanto no Gunicorn quanto no modo local."""
    if not any(thread.name == "camera-capture" for thread in threading.enumerate()):
        threading.Thread(target=capture_loop, name="camera-capture", daemon=True).start()
        threading.Thread(target=detect_loop, name="camera-detect", daemon=True).start()
        threading.Thread(target=saude_loop, name="camera-saude", daemon=True).start()
        if R2_ENABLED:
            threading.Thread(target=r2_sync_loop, name="camera-r2", daemon=True).start()


if __name__ == "__main__":
    _selfcheck()
    os.makedirs(FOTOS_DIR, exist_ok=True)
    os.makedirs(VIDEOS_DIR, exist_ok=True)
    start_capture_worker()
    app.run(host="0.0.0.0", port=HTTP_PORT, threaded=True)
