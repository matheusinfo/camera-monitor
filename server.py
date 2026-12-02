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
        saude["ultimo_quadro"] = time.time()
        with lock:
            detect_slot["frame"] = frame   # ninguém escreve nele: o desenho vai numa cópia
            detect_slot["ts"] = time.time()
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


@app.route("/status")
def status():
    with lock:
        frame = detect_slot["frame"]
        return jsonify(connected=state["connected"],
                       detections=state["detections"],
                       # para o modo HD desenhar as caixas no instante certo
                       det_ts=detect_slot["dets_ts"],
                       quadro=tamanho(frame) if frame is not None else None,
                       events=list(state["events"]),
                       push=push_ligado(), hd=bool(HLS_URL),
                       r2=R2_ENABLED, gravando=_gravacao_ativa["nome"] is not None)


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


# Icone da aba: camera clara no fundo do cabecalho, lente azul e ponto vermelho
# de gravacao. Fica no codigo para nao mudar o COPY dos Dockerfiles.
FAVICON = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<rect width="64" height="64" rx="14" fill="#1f2937"/>
<path d="M23 16h18l4 7h7a4 4 0 0 1 4 4v21a4 4 0 0 1-4 4H12a4 4 0 0 1-4-4V27a4 4 0 0 1 4-4h7z" fill="#e5e7eb"/>
<circle cx="32" cy="37" r="11" fill="#1f2937"/>
<circle cx="32" cy="37" r="6.5" fill="#38bdf8"/>
<circle cx="49" cy="30" r="3" fill="#ef4444"/>
</svg>"""


# /favicon.ico: navegador que nao le o <link> pede esse caminho por conta propria.
@app.route("/favicon.svg")
@app.route("/favicon.ico")
def favicon():
    return Response(FAVICON, mimetype="image/svg+xml",
                    headers={"Cache-Control": "public, max-age=86400"})


PAGE = """<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Monitor da Câmera</title>
<link rel="icon" type="image/svg+xml" href="/favicon.svg"><style>
  body{margin:0;font:14px system-ui,sans-serif;background:#111827;color:#e5e7eb}
  header{padding:14px 20px;background:#1f2937;display:flex;flex-wrap:wrap;gap:12px;align-items:center}
  h1{font-size:16px;margin:0}
  #modobox{margin-left:auto;display:flex;flex-wrap:wrap;gap:6px;align-items:center;color:#9ca3af}
  #modobox select,#modobox input{background:#374151;color:#e5e7eb;border:0;border-radius:6px;padding:5px 8px;font:inherit}
  #push.off{color:#fbbf24}
  #st{padding:3px 10px;border-radius:99px;font-size:12px;background:#7f1d1d}
  #st.on{background:#14532d}
  #snd,#pip,#au,#aual{background:#374151;color:#e5e7eb;border:0;border-radius:6px;padding:6px 12px;cursor:pointer}
  #snd{margin-left:auto}
  #hist,#vids{background:#374151;color:#e5e7eb;border-radius:6px;padding:6px 12px;text-decoration:none}
  .todas{display:block;margin-top:10px;color:#93c5fd;text-decoration:none}
  .links-rodape{display:flex;gap:14px;flex-wrap:wrap;margin-top:10px}
  .links-rodape .todas{margin-top:0}
  #snd.on,#au.on,#aual.on{background:#1d4ed8}
  .mais{color:#93c5fd;text-decoration:none;margin-left:4px}
  .ver-vid{background:#1d4ed8;color:#e5e7eb;border:0;border-radius:6px;padding:2px 8px;
           margin-left:6px;font-size:12px;cursor:pointer;vertical-align:middle}
  .rec{display:inline-block;margin-left:6px;padding:1px 7px;border-radius:99px;
       font-size:11px;background:#7f1d1d;color:#fecaca}
  #vmodal{position:fixed;inset:0;background:rgba(0,0,0,.92);display:flex;flex-direction:column;
          align-items:center;justify-content:center;gap:10px;z-index:10;padding:12px}
  #vmodal[hidden]{display:none}
  #vmodal video{max-width:96vw;max-height:78vh;border-radius:6px;background:#000}
  #vmodal .nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:center}
  #vmodal button{background:#374151;color:#e5e7eb;border:0;border-radius:6px;padding:7px 14px;cursor:pointer}
  #vmodal a{color:#93c5fd;text-decoration:none}
  #verro{color:#fbbf24;font-size:13px;text-align:center}
  main{display:grid;grid-template-columns:2fr 1fr;gap:16px;padding:16px;max-width:1300px;margin:auto}
  @media(max-width:900px){main{grid-template-columns:1fr}}
  img{width:100%;border-radius:8px;background:#000;min-height:240px}
  section{background:#1f2937;border-radius:8px;padding:14px}
  h2{font-size:13px;margin:0 0 10px;text-transform:uppercase;letter-spacing:.05em;color:#9ca3af}
  .tag{display:inline-block;margin:0 6px 6px 0;padding:4px 10px;border-radius:99px;font-size:13px}
  .pessoa{background:#7c2d12}.animal{background:#14532d}.veiculo{background:#1e3a8a}
  ul{list-style:none;margin:0;padding:0;font-size:13px}
  li{padding:6px 0;border-bottom:1px solid #374151}
  li time{color:#9ca3af;margin-right:8px}
  .empty{color:#6b7280}
  .thumb{display:block;width:100%;border-radius:6px;margin-top:6px}
  #painel{background:#1f2937;border-radius:8px;padding:6px}
  .barra{display:flex;gap:6px;align-items:center;margin-bottom:6px}
  .barra button{background:#374151;color:#e5e7eb;border:0;border-radius:6px;
                padding:4px 9px;font-size:15px;line-height:1.1;cursor:pointer}
  .barra button.on{background:#1d4ed8}
  #st{width:10px;height:10px;padding:0;border-radius:50%;background:#7f1d1d;flex:none}
  #st.on{background:#22c55e}
  /* setas por cima da imagem: PTZ sem gastar altura */
  .cam{position:relative;line-height:0}
  .cam img,.cam video{width:100%;border-radius:6px;display:block;background:#000}
  .cam canvas{position:absolute;left:0;top:0;pointer-events:none}
  .cam [hidden]{display:none}
  #hd{margin-left:auto;font-size:12px;font-weight:600}
  #hd:disabled{opacity:.4;cursor:default}
  .seta{position:absolute;top:50%;transform:translateY(-50%);border:0;cursor:pointer;
        background:rgba(17,24,39,.55);color:#e5e7eb;border-radius:8px;
        padding:16px 7px;font-size:15px;opacity:.35;transition:opacity .15s}
  .cam:hover .seta{opacity:.9}
  .seta:active{background:#1d4ed8}
  .seta{touch-action:none;user-select:none;-webkit-user-select:none}
  #pos{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
  #pos button{background:#374151;color:#e5e7eb;border:0;border-radius:6px;padding:4px 9px;cursor:pointer}
  #pos .x{padding:4px 6px;margin-left:-6px;border-radius:0 6px 6px 0;color:#9ca3af}
  #pos .ir{border-radius:6px 0 0 6px}
  .esq{left:6px} .dir{right:6px}
    .cima{top:6px;left:50%;transform:translateX(-50%)}
    .baixo{top:auto;bottom:6px;left:50%;transform:translateX(-50%)}
  #now{position:absolute;left:6px;right:6px;bottom:6px;line-height:1.5}
  #now:empty{display:none}
  #aviso{text-align:center;color:#9ca3af;padding:20px}
  body.so-pip header h1,body.so-pip .lista{display:none}
  body.so-pip main{grid-template-columns:1fr;padding:8px}
</style></head><body>
<header><h1>📷 Monitor da Câmera{{LOCAL}}</h1>
<span id="modobox"><select id="modo" title="push no celular quando houver alerta (as fotos ficam sempre)">
  <option value="armado">🔔 Push sempre</option><option value="em_casa">🏠 Em casa: sem push</option>
  <option value="horario">🕘 Em casa no horário</option></select>
  <span id="horario" hidden>das <input type="time" id="ini"> às <input type="time" id="fim"></span>
  <span id="push" hidden></span></span>
<a id="hist" href="/historico" target="_blank" title="todas as fotos, por dia">🗂 Histórico</a>
<a id="vids" href="/videos" target="_blank" title="gravações de 10s dos alertas">🎬 Vídeos</a>
<button id="pip" title="Painel flutuante por cima de tudo, com todos os controles">🗗 PiP</button></header>
<main>
  <!-- #painel é movido inteiro para a janela de PiP: os controles vão junto, com
       os mesmos nós do DOM, então todos os handlers continuam valendo -->
  <div id="painel">
    <div class="barra"><span id="st" title="desconectado"></span>
      <button id="snd" title="bipe de alerta">🔕</button>
      <button id="au" title="áudio da câmera">🔇</button>
      <button id="aual" title="ligar o áudio sozinho por 20s quando houver detecção">🔈</button>
      <button id="hd" hidden title="vídeo em alta (stream principal), com alguns segundos de atraso">HD</button>
    </div>
        <div class="cam"><img src="/stream" alt="stream da câmera">
      <video id="vid" muted playsinline hidden></video><canvas id="cx" hidden></canvas>
            <button class="seta cima" data-d="cima" title="inclinar para cima">▲</button>
      <button class="seta esq" data-d="esquerda" title="girar para a esquerda">◀</button>
      <button class="seta dir" data-d="direita" title="girar para a direita">▶</button>
            <button class="seta baixo" data-d="baixo" title="inclinar para baixo">▼</button>
      <div id="now"></div>
    </div>
    <div id="pos"></div>
  </div>
  <div class="lista">
    <section><h2>Notificações</h2>
      <ul id="log"><li class="empty">nenhuma ainda</li></ul>
      <div class="links-rodape">
        <a class="todas" href="/historico" target="_blank">ver todas as fotos →</a>
        <a class="todas" href="/videos" target="_blank">ver vídeos →</a>
      </div></section>
  </div>
</main>
<p id="aviso" hidden>painel aberto na janela flutuante</p>
<div id="vmodal" hidden>
  <video id="vplay" controls playsinline></video>
  <div id="verro" hidden>Este navegador não conseguiu decodificar H.265. Tente Chrome, Edge ou Safari, ou baixe o vídeo.</div>
  <div class="nav"><span id="vtit"></span><a id="vdl" target="_blank" download>baixar</a><button id="vfechar" title="fechar (Esc)">✕</button></div>
</div>
<script>
let ctx=null, lastEv=null, lastLogHtml='';
// guardados uma vez: quando o painel vai para o PiP, document.getElementById
// daqui deixa de achá-los (eles passam a viver no documento da outra janela)
const painel=document.getElementById('painel'), elSt=document.getElementById('st'),
      elNow=document.getElementById('now'), elLog=document.getElementById('log');
const snd=document.getElementById('snd');
function setSnd(on){ snd.className=on?'on':''; snd.textContent=on?'🔔':'🔕';
  snd.title=on?'bipe de alerta ligado':'bipe de alerta desligado'; localStorage.setItem('snd',on?'1':'0'); }
snd.onclick=()=>{ const on=!ctx; if(on){ctx=new AudioContext(); beep();} else {ctx.close(); ctx=null;} setSnd(on); };
if(localStorage.getItem('snd')==='1'){ snd.title='clique para reativar o bipe'; }
// o navegador só libera áudio após um clique: qualquer clique religa o som se ele estava ligado
document.addEventListener('click',()=>{ if(!ctx && localStorage.getItem('snd')==='1'){ ctx=new AudioContext(); setSnd(true); } });
function beep(){ // 3 bipes, 880 Hz — o navegador só toca áudio depois de um clique
  if(!ctx) return;
  for(let i=0;i<3;i++){ const o=ctx.createOscillator(), g=ctx.createGain();
    o.connect(g); g.connect(ctx.destination); o.frequency.value=880;
    const t=ctx.currentTime+i*0.25; g.gain.setValueAtTime(0.3,t); g.gain.exponentialRampToValueAtTime(0.001,t+0.2);
    o.start(t); o.stop(t+0.2); }
}
async function tick(){
  try{
    const s = await (await fetch('/status')).json();
    const st = elSt;
    st.title = s.connected ? 'ao vivo' : 'desconectado';
    st.className = s.connected ? 'on' : '';
    elNow.innerHTML = s.detections.length
      ? s.detections.map(d=>`<span class="tag ${d.category}">${d.label} ${Math.round(d.confidence*100)}%</span>`).join('')
      : '';
    const newest = s.events[0] ? s.events[0].time + s.events[0].photo : null;
    if(lastEv !== null && newest && newest !== lastEv){ beep(); pipAlert(); audioNoAlerta(); }
    lastEv = newest || '';
    mostraPush(s.push);
    quadro = s.quadro;
    if(s.det_ts && (!hdHist.length || hdHist[hdHist.length-1].ts !== s.det_ts)){
      hdHist.push({ts:s.det_ts, dets:s.detections}); if(hdHist.length>80) hdHist.shift(); }
    if(hdb.hidden && s.hd){ hdb.hidden=false; if(localStorage.getItem('hd')==='1' && hevcOk) hdLiga(true); }
    const logHtml = s.events.length
      ? s.events.map(e=>`<li><time>${e.time}</time>${e.silencioso?'<span title="em casa: sem push">🏠</span> ':''}${e.title} — ${e.msg}${e.fotos>1?`<a class="mais" href="/historico?visita=${encodeURIComponent(e.visita)}" target="_blank">+${e.fotos-1} foto${e.fotos>2?'s':''}</a>`:''}${e.gravando?'<span class="rec">⏺ gravando…</span>':(e.video?`<button class="ver-vid" data-v="${e.video}" data-t="${e.time} · ${e.title}">▶ Vídeo</button>`:'')}${e.photo?`<a href="/fotos/${e.photo}" target="_blank"><img class="thumb" src="/fotos/${e.photo}" loading="lazy"></a>`:''}</li>`).join('')
      : '<li class="empty">nenhuma ainda</li>';
    if(logHtml !== lastLogHtml){ elLog.innerHTML = logHtml; lastLogHtml = logHtml; }
  }catch(e){}
}
const vmodal=document.getElementById('vmodal'), vplay=document.getElementById('vplay'),
      vtit=document.getElementById('vtit'), vdl=document.getElementById('vdl'), verro=document.getElementById('verro');
function abreVideo(nome, tit){
  verro.hidden=true; vtit.textContent=tit||nome;
  const u='/videos/'+encodeURIComponent(nome);
  vdl.href=u; vdl.download=nome; vplay.src=u; vmodal.hidden=false; vplay.play().catch(()=>{});
}
function fechaVideo(){ vplay.pause(); vplay.removeAttribute('src'); vplay.load(); vmodal.hidden=true; }
vplay.onerror=()=>{ if(vplay.getAttribute('src')) verro.hidden=false; };
document.getElementById('vfechar').onclick=fechaVideo;
vmodal.onclick=e=>{ if(e.target===vmodal) fechaVideo(); };
document.addEventListener('keydown',e=>{ if(e.key==='Escape'&&!vmodal.hidden) fechaVideo(); });
elLog.onclick=e=>{ const b=e.target.closest('.ver-vid'); if(b) abreVideo(b.dataset.v, b.dataset.t); };
// áudio da câmera: /audio manda PCM16 16 kHz; tocamos com Web Audio (fila de ~150 ms)
const au=document.getElementById('au'); let actx=null, auAbort=null;
function setAu(on){ au.className=on?'on':''; au.textContent=on?'🔊':'🔇';
  au.title=on?'áudio da câmera ligado':'áudio da câmera'; localStorage.setItem('cam',on?'1':'0'); }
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
  if(auAbort===ab){ setTimeout(()=>camAudio(true),2000); } // caiu sem ser desligado: reconecta
}
au.onclick=()=>{ const on=!auAbort; camAudio(on); setAu(on); porAlerta=false; };
// áudio no alerta: liga o som da câmera sozinho por ALERTA_S quando chega notificação
const ALERTA_S=20, aual=document.getElementById('aual');
let porAlerta=false, alertaTimer=null;
function setAual(on){ aual.className=on?'on':''; aual.textContent=on?'🔊':'🔈';
  aual.title=(on?'ligado: ':'desligado: ')+'áudio sozinho por 20s quando houver detecção';
  localStorage.setItem('aual',on?'1':'0'); }
aual.onclick=()=>{ const on=aual.className!=='on';
  if(on){ actx=actx||new AudioContext(); actx.resume(); }   // arma o contexto durante o clique
  setAual(on); };
if(localStorage.getItem('aual')==='1') setAual(true);
function audioNoAlerta(){
  if(localStorage.getItem('aual')!=='1') return;
  if(!auAbort){ camAudio(true); setAu(true); porAlerta=true; }   // não mexe se já está ligado na mão
  clearTimeout(alertaTimer);
  alertaTimer=setTimeout(()=>{ if(porAlerta){ camAudio(false); setAu(false); porAlerta=false; } }, ALERTA_S*1000);
}
if(localStorage.getItem('cam')==='1'){ au.title='clique para reativar o áudio'; }
document.addEventListener('click',()=>{ if(!auAbort && localStorage.getItem('cam')==='1'){ camAudio(true); setAu(true); }
  if(localStorage.getItem('aual')==='1'){ actx=actx||new AudioContext(); actx.resume(); } });
// PTZ: segurar a seta anda sem parar (um passo por vez, ~0,75s cada); um
// clique é um passo. No PiP, os controles de mídia ⏮ ⏭ (lá não há DOM).
let segurando=null;
async function girar(d){
  segurando=d;
  do{ try{ await fetch('/ptz/'+d,{method:'POST'}); }catch(e){ break; } }while(segurando===d);
}
function passo(d){ girar(d); segurando=null; }
painel.querySelectorAll('.seta').forEach(b=>{
  b.onpointerdown=e=>{ e.preventDefault(); girar(b.dataset.d); };
  b.onpointerup=b.onpointerleave=b.onpointercancel=()=>{ segurando=null; };
  b.oncontextmenu=e=>e.preventDefault();   // segurar no celular não abre menu
});
// posições salvas: ir, apagar (×) e salvar a atual (＋)
const elPos=document.getElementById('pos');
async function posicoes(){
  try{
    const l=await (await fetch('/posicoes')).json();
    elPos.innerHTML=l.map(n=>`<span><button class="ir" data-n="${n}" title="ir para ${n}">📍 ${n}</button><button class="x" data-n="${n}" title="apagar ${n}">×</button></span>`).join('')
      +'<button id="salvar" title="salvar a posição atual da câmera">＋ posição</button>';
  }catch(e){}
}
elPos.onclick=async e=>{
  const b=e.target.closest('button'); if(!b) return;
  const url=n=>'/posicoes/'+encodeURIComponent(n);
  if(b.id==='salvar'){
    const n=(prompt('Nome da posição (ex.: portão, garagem):')||'').trim(); if(!n) return;
    const r=await fetch(url(n),{method:'PUT'}); if(!r.ok) alert(await r.text());
  }else if(b.classList.contains('x')){
    if(!confirm('Apagar a posição "'+b.dataset.n+'"?')) return;
    await fetch(url(b.dataset.n),{method:'DELETE'});
  }else{ segurando=null; await fetch(url(b.dataset.n),{method:'POST'}); }
  posicoes();
};
posicoes();
if('mediaSession' in navigator){
  navigator.mediaSession.metadata=new MediaMetadata({title:'Monitor da Câmera',artist:'⏮ ⏭ giram a câmera'});
  navigator.mediaSession.setActionHandler('previoustrack',()=>passo('esquerda'));
  navigator.mediaSession.setActionHandler('nexttrack',()=>passo('direita'));
}
// PiP: janela flutuante com o painel inteiro dentro (Document PiP).
// Movemos o nó real do painel para lá e o trazemos de volta ao fechar.
const pip=document.getElementById('pip');
let pipWin=null;
pip.onclick=async()=>{
  if(pipWin){ pipWin.close(); return; }
  if(!window.documentPictureInPicture){
    alert('Esta janela flutuante precisa de Chrome ou Edge 116+.'); return; }
  pipWin=await documentPictureInPicture.requestWindow({width:480,height:330,disallowReturnToOpener:true});
  document.querySelectorAll('style').forEach(e=>pipWin.document.head.append(e.cloneNode(true)));
  const extra=pipWin.document.createElement('style');
  extra.textContent='body{margin:0;background:#111827}#painel{border-radius:0;min-height:100vh}';
  pipWin.document.head.append(extra);
  pipWin.document.body.append(painel);        // move o painel de verdade
  if(hls) vid.play().catch(()=>{});            // o vídeo pausa ao mudar de janela
  document.getElementById('aviso').hidden=false;
  pipWin.addEventListener('pagehide',()=>{
    document.querySelector('main').prepend(painel);   // devolve para a página
    if(hls) vid.play().catch(()=>{});
    document.getElementById('aviso').hidden=true; pipWin=null;
  });
};
// modo "só o painel": aberto pelo abrir-pip.sh, entra em PiP no primeiro clique
if(location.search.includes('pip=1')){
  document.body.classList.add('so-pip');
  document.addEventListener('click',()=>{ if(!pipWin) pip.click(); },{once:true});
}
function pipAlert(){ // pisca a borda do painel ~2,4s, esteja ele na página ou no PiP
  painel.style.outline='4px solid #ef4444';
  setTimeout(()=>{ painel.style.outline=''; },2400); }
// modo em casa: as fotos continuam, o push no celular não (sempre, ou no horário)
const selModo=document.getElementById('modo'), elHor=document.getElementById('horario'),
      ini=document.getElementById('ini'), fim=document.getElementById('fim'), elPush=document.getElementById('push');
function mostraPush(p){ elPush.hidden=selModo.value!=='horario';
  elPush.textContent=p?'agora: push ligado':'agora: sem push'; elPush.className=p?'':'off'; }
function mostraModo(m){ selModo.value=m.modo; ini.value=m.inicio; fim.value=m.fim;
  elHor.hidden=m.modo!=='horario'; mostraPush(m.push); }
async function salvaModo(){
  try{ const r=await fetch('/modo',{method:'POST',headers:{'Content-Type':'application/json'},
         body:JSON.stringify({modo:selModo.value,inicio:ini.value,fim:fim.value})});
    if(r.ok) mostraModo(await r.json()); else alert(await r.text()); }catch(e){}
}
selModo.onchange=salvaModo; ini.onchange=fim.onchange=()=>{ if(ini.value&&fim.value) salvaModo(); };
fetch('/modo').then(r=>r.json()).then(mostraModo).catch(()=>{});
// HD: HLS do stream principal, que o MediaMTX só copia (o aparelho não
// decodifica nada). Enquanto isso o MJPEG fecha e o aparelho para de gerar JPEG.
// O HLS chega alguns segundos atrasado: as caixas vão num canvas, com a análise
// do instante que está na tela (det_ts do /status x playingDate do hls.js,
// que vem do PROGRAM-DATE-TIME; os dois são o relógio do aparelho).
const img=painel.querySelector('.cam img'), vid=painel.querySelector('#vid'),
      cx=painel.querySelector('#cx'), hdb=painel.querySelector('#hd');
const HLSJS='https://cdn.jsdelivr.net/npm/hls.js@1.7.3/dist/hls.min.js',
      HLSJS_SRI='sha384-cciJ0zi8d1uMKC2zJd7jvPY4HQt7W4ByUI/FlMkltvBi31aW61rcpVBhpmW8/NwX';
const COR={pessoa:'#ffb450',animal:'#78ff78',veiculo:'#50beff'};
const MSE=window.ManagedMediaSource||window.MediaSource;
const hevcOk=!!MSE && ['hvc1.1.6.L93.B0','hev1.1.6.L93.B0'].some(c=>MSE.isTypeSupported(`video/mp4; codecs="${c}"`));
let hls=null, hdHist=[], quadro=null;
if(!hevcOk){ hdb.disabled=true; hdb.title='este navegador não toca H.265 (tente Chrome, Edge ou Safari)'; }
function carregaHlsJs(){
  return window.Hls ? Promise.resolve() : new Promise((ok,erro)=>{
    const sc=document.createElement('script'); sc.src=HLSJS; sc.integrity=HLSJS_SRI;
    sc.crossOrigin='anonymous'; sc.onload=ok; sc.onerror=erro; document.head.append(sc); });
}
async function hdLiga(on, avisar){
  if(hls){ hls.destroy(); hls=null; }
  hdb.className=on?'on':''; localStorage.setItem('hd',on?'1':'0');
  if(!on){ vid.hidden=cx.hidden=true; img.hidden=false; img.src='/stream'; return; }
  const falhou=msg=>{ hdLiga(false); if(avisar) alert(msg); else hdb.title=msg; };
  try{ await carregaHlsJs(); }catch(e){ return falhou('não deu para carregar o hls.js'); }
  if(!Hls.isSupported()) return falhou('este navegador não toca HLS');
  img.src='data:,'; img.hidden=true; vid.hidden=cx.hidden=false;
  hls=new Hls({liveSyncDurationCount:2, manifestLoadingMaxRetry:8, levelLoadingMaxRetry:8});
  hls.on(Hls.Events.ERROR,(ev,d)=>{ if(d.fatal) falhou(d.details==='manifestIncompatibleCodecsError'
    ? 'este navegador não toca H.265' : 'o HD caiu ('+d.details+')'); });
  hls.loadSource('/hd/index.m3u8'); hls.attachMedia(vid); vid.play().catch(()=>{});
  const h=hls; requestAnimationFrame(function desenha(){ if(hls!==h) return; caixasHd(); requestAnimationFrame(desenha); });
}
function caixasHd(){
  const w=vid.clientWidth, h=vid.clientHeight;
  if(cx.width!==w || cx.height!==h){ cx.width=w; cx.height=h; }
  const g=cx.getContext('2d'); g.clearRect(0,0,w,h);
  const quando=hls.playingDate; if(!quando || !quadro) return;
  const t=quando.getTime()/1000;
  let a=null; for(const x of hdHist){ if(x.ts<=t) a=x; else break; }   // última análise até o quadro na tela
  if(!a) return;
  const sx=w/quadro[0], sy=h/quadro[1];
  g.lineWidth=2; g.font='600 13px system-ui,sans-serif';
  for(const d of a.dets){
    const [x1,y1,x2,y2]=d.box; g.strokeStyle=g.fillStyle=COR[d.category]||'#fff';
    g.strokeRect(x1*sx,y1*sy,(x2-x1)*sx,(y2-y1)*sy);
    g.fillText(`${d.label} ${Math.round(d.confidence*100)}%`, x1*sx+2, Math.max(14,y1*sy-5));
  }
}
hdb.onclick=()=>hdLiga(!hls, true);
setInterval(tick, 1500); tick();
</script></body></html>"""
PAGE = PAGE.replace("{{LOCAL}}", f' <span style="color:#9ca3af;font-weight:400">· '
                    f'{html.escape(PAINEL_LOCAL)}</span>' if PAINEL_LOCAL else "")


HISTORICO = """<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Histórico da Câmera</title>
<link rel="icon" type="image/svg+xml" href="/favicon.svg"><style>
  body{margin:0;font:14px system-ui,sans-serif;background:#111827;color:#e5e7eb}
  header{padding:14px 20px;background:#1f2937;display:flex;flex-wrap:wrap;gap:10px;align-items:center;
         position:sticky;top:0;z-index:1}
  h1{font-size:16px;margin:0}
  .abas{display:flex;gap:4px;background:#111827;padding:3px;border-radius:8px;margin-right:auto}
  .aba{background:transparent;color:#9ca3af;border:0;border-radius:6px;padding:5px 12px;font:inherit;cursor:pointer}
  .aba.on{background:#1d4ed8;color:#e5e7eb;font-weight:600}
  select,.cat{background:#374151;color:#e5e7eb;border:0;border-radius:6px;padding:6px 10px;font:inherit;cursor:pointer}
  .cat.on{background:#1d4ed8}
  a{color:#93c5fd;text-decoration:none}
  main{padding:16px;max-width:1300px;margin:auto}
  h2{font-size:13px;margin:22px 0 10px;text-transform:uppercase;letter-spacing:.05em;color:#9ca3af}
  h2:first-child{margin-top:0}
  .grade{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(220px,40vw),1fr));gap:10px}
  figure{margin:0;background:#1f2937;border-radius:8px;overflow:hidden;cursor:pointer;position:relative}
  figure img,figure video{display:block;width:100%;aspect-ratio:16/9;object-fit:cover;background:#000}
  figcaption{padding:6px 8px;display:flex;gap:6px;justify-content:space-between;align-items:center;color:#9ca3af}
  .tag{padding:1px 8px;border-radius:99px;font-size:12px;color:#e5e7eb}
  .pessoa{background:#7c2d12}.animal{background:#14532d}.veiculo{background:#1e3a8a}
  .n{position:absolute;top:6px;right:6px;background:rgba(17,24,39,.8);border-radius:99px;padding:1px 8px;font-size:12px}
  .vbadge{position:absolute;top:6px;left:6px;background:rgba(29,78,216,.9);color:#e5e7eb;border-radius:99px;padding:1px 8px;font-size:12px}
  .play{position:absolute;left:50%;top:42%;transform:translate(-50%,-50%);width:44px;height:44px;border-radius:50%;
        background:rgba(17,24,39,.78);color:#fff;display:flex;align-items:center;justify-content:center;
        font-size:18px;padding-left:3px;box-sizing:border-box;pointer-events:none}
  .rot{font-size:12px}.rot.falso{color:#f87171}.rot.real{color:#4ade80}
  figure.falso img{opacity:.45}
  #vazio{color:#6b7280;text-align:center;padding:40px}
  #mais{display:block;margin:20px auto;background:#374151;color:#e5e7eb;border:0;border-radius:6px;padding:8px 16px;cursor:pointer}
  #zoom,#vzoom{position:fixed;inset:0;background:rgba(0,0,0,.92);display:flex;flex-direction:column;
         align-items:center;justify-content:center;gap:8px;z-index:2;padding:10px}
  #zoom[hidden],#vzoom[hidden]{display:none}
  #zoom img,#vzoom video{max-width:96vw;max-height:78vh;border-radius:6px;background:#000}
  #zoom .nav,#vzoom .nav{display:flex;flex-wrap:wrap;justify-content:center;gap:10px;align-items:center;padding:0 8px}
  #zoom button,#vzoom button{background:#374151;color:#e5e7eb;border:0;border-radius:6px;padding:8px 14px;font-size:15px;cursor:pointer}
  #zoom .rotular button{font-size:14px}
  #zoom #real.on{background:#15803d} #zoom #falso.on{background:#b91c1c}
  #zoom #vervid{background:#1d4ed8}
  #verro{color:#fbbf24;font-size:13px;text-align:center}
</style></head><body>
<header><h1>🗂 Histórico</h1>
  <div class="abas">
    <button class="aba on" data-aba="fotos">📷 Fotos</button>
    <button class="aba" data-aba="videos">🎬 Vídeos</button>
  </div>
  <select id="dia" title="dia"></select>
  <button class="cat on" data-c="">Todas</button><button class="cat" data-c="pessoa">Pessoa</button>
  <button class="cat" data-c="animal">Animal</button><button class="cat" data-c="veiculo">Carro</button>
  <a href="/">← ao vivo</a></header>
<main id="lista"></main>
<div id="zoom" hidden><img alt="foto do alerta"><div class="nav">
  <button id="ant" title="foto anterior (←)">◀</button><span id="leg"></span>
  <button id="prox" title="próxima foto (→)">▶</button>
  <button id="vervid" hidden title="assistir gravação de 10s desta visita">▶ Vídeo 10s</button>
  <a id="abrir" target="_blank">abrir</a><button id="fechar" title="fechar (Esc)">✕</button></div>
  <div class="nav rotular">esta visita foi
  <button id="real" title="alerta certo (C)">✓ alerta certo</button>
  <button id="falso" title="falso alarme (F)">✗ falso alarme</button></div></div>
<div id="vzoom" hidden><video id="vplayer" controls playsinline></video>
  <div id="verro" hidden>Este navegador não conseguiu decodificar H.265. Tente Chrome, Edge ou Safari, ou baixe o vídeo.</div>
  <div class="nav">
  <button id="vant" title="vídeo anterior (←)">◀</button><span id="vleg"></span>
  <button id="vprox" title="próximo vídeo (→)">▶</button>
  <button id="verfoto" hidden>📷 Ver foto</button>
  <a id="vabrir" target="_blank" download>baixar</a><button id="vfechar" title="fechar (Esc)">✕</button></div></div>
<script>
// Fotos: um card por visita (as fotos seguidas da mesma pessoa/bicho/carro).
// Vídeos: um card por clipe de 10s gravado no alerta, com poster da foto.
const NOMES={pessoa:'Pessoa',animal:'Animal',veiculo:'Carro'}, LOTE=120;
const ROT={real:'✓ certo',falso:'✗ falso'};
let aba=(location.pathname==='/videos'||new URLSearchParams(location.search).get('aba')==='videos')?'videos':'fotos';
let todas=[], vistas=[], cards=[], todosVids=[], vidsVistos=[], mostrando=0, cat='', aberta=-1, vAberta=-1;
const $=id=>document.getElementById(id), lista=$('lista'), selDia=$('dia'), vplayer=$('vplayer');
const fmtDia=d=>new Date(d+'T12:00').toLocaleDateString('pt-BR',{weekday:'long',day:'2-digit',month:'2-digit',year:'numeric'});
const fmtBytes=b=>!b?'':b>=1048576?(b/1048576).toFixed(1)+' MB':Math.max(1,Math.round(b/1024))+' KB';
const daVisita=v=>todas.filter(f=>f.visita===v);
function atualizaAbas(){
  document.querySelectorAll('.aba').forEach(b=>b.classList.toggle('on',b.dataset.aba===aba));
  document.title=aba==='videos'?'Vídeos da Câmera':'Histórico da Câmera';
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
  const v=new URLSearchParams(location.search).get('visita');   // link "+N fotos" do painel
  if(v && aba==='fotos'){ const i=vistas.findIndex(f=>f.visita===v); if(i>=0) abrir(i); }
}
function filtrar(){
  mostrando=0; lista.innerHTML='';
  if(aba==='videos'){
    vidsVistos=todosVids.filter(v=>(!selDia.value||v.dia===selDia.value)&&(!cat||v.cat===cat));
    maisVideos();
  }else{
    vistas=todas.filter(f=>(!selDia.value||f.dia===selDia.value)&&(!cat||f.cat===cat));
    cards=vistas.map((f,i)=>i).filter(i=>i===0||vistas[i-1].visita!==vistas[i].visita);
    mais();
  }
}
function card(k){
  const i=cards[k], n=(cards[k+1]??vistas.length)-i, f=vistas[i], ult=vistas[i+n-1], r=f.rotulo;
  const hora=n>1&&ult.hora.slice(0,5)!==f.hora.slice(0,5)?`${f.hora.slice(0,5)}–${ult.hora.slice(0,5)}`:f.hora;
  const vid=vistas.slice(i,i+n).find(x=>x.video)?.video;
  return `<figure data-i="${i}" data-v="${f.visita}" class="${r||''}"><img src="/fotos/${f.photo}" loading="lazy" alt="">
    ${vid?'<span class="vbadge">🎬 10s</span>':''}
    ${n>1?`<span class="n">${n} fotos</span>`:''}
    <figcaption><span>${hora}</span><span class="rot ${r||''}">${r?ROT[r]:''}</span><span class="tag ${f.cat}">${NOMES[f.cat]}</span></figcaption></figure>`;
}
function cardVideo(k){
  const v=vidsVistos[k], tam=fmtBytes(v.tamanho);
  const midia=v.photo
    ? `<img src="/fotos/${v.photo}" loading="lazy" alt="">`
    : `<video src="/videos/${v.video}#t=0.5" preload="metadata" muted playsinline></video>`;
  return `<figure data-vi="${k}">${midia}<span class="play">▶</span>
    ${tam?`<span class="n">${tam}</span>`:''}
    <figcaption><span>${v.hora}</span><span class="tag ${v.cat}">${NOMES[v.cat]}</span></figcaption></figure>`;
}
function mais(){   // em lotes: com milhares de fotos, a página não monta tudo de uma vez
  $('mais')?.remove();
  if(!cards.length){ lista.innerHTML='<p id="vazio">nenhuma foto</p>'; return; }
  const fim=Math.min(cards.length,mostrando+LOTE);
  for(let k=mostrando;k<fim;k++){
    const dia=vistas[cards[k]].dia;
    let g=lista.lastElementChild;
    if(!g||g.dataset.dia!==dia){
      const nv=cards.filter(i=>vistas[i].dia===dia).length, nf=vistas.filter(f=>f.dia===dia).length;
      lista.insertAdjacentHTML('beforeend',`<h2>${fmtDia(dia)} · ${nv} alerta${nv>1?'s':''}${nf>nv?` · ${nf} fotos`:''}</h2><div class="grade" data-dia="${dia}"></div>`);
      g=lista.lastElementChild;
    }
    g.insertAdjacentHTML('beforeend',card(k));
  }
  mostrando=fim;
  if(mostrando<cards.length)
    lista.insertAdjacentHTML('beforeend',`<button id="mais">mostrar mais (${cards.length-mostrando} alertas restantes)</button>`);
}
function maisVideos(){
  $('mais')?.remove();
  if(!vidsVistos.length){ lista.innerHTML='<p id="vazio">nenhum vídeo gravado ainda</p>'; return; }
  const fim=Math.min(vidsVistos.length,mostrando+LOTE);
  for(let k=mostrando;k<fim;k++){
    const dia=vidsVistos[k].dia;
    let g=lista.lastElementChild;
    if(!g||g.dataset.dia!==dia){
      const nv=vidsVistos.filter(v=>v.dia===dia).length;
      lista.insertAdjacentHTML('beforeend',`<h2>${fmtDia(dia)} · ${nv} vídeo${nv>1?'s':''}</h2><div class="grade" data-dia="${dia}"></div>`);
      g=lista.lastElementChild;
    }
    g.insertAdjacentHTML('beforeend',cardVideo(k));
  }
  mostrando=fim;
  if(mostrando<vidsVistos.length)
    lista.insertAdjacentHTML('beforeend',`<button id="mais">mostrar mais (${vidsVistos.length-mostrando} vídeos restantes)</button>`);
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
  z.querySelector('img').src='/fotos/'+f.photo; $('abrir').href='/fotos/'+f.photo;
  $('leg').textContent=`${fmtDia(f.dia)} ${f.hora} · ${NOMES[f.cat]}`+
    (vs.length>1?` · foto ${vs.indexOf(f)+1} de ${vs.length} da visita`:'');
  $('real').classList.toggle('on',f.rotulo==='real'); $('falso').classList.toggle('on',f.rotulo==='falso');
  const vid=f.video||vs.find(x=>x.video)?.video;
  const bv=$('vervid'); bv.hidden=!vid; bv.dataset.v=vid||'';
  z.hidden=false;
}
function abrirVideoObj(v, idx){
  fechar();
  vAberta=idx;
  $('verro').hidden=true;
  const u='/videos/'+encodeURIComponent(v.video);
  vplayer.src=u; $('vabrir').href=u; $('vabrir').download=v.video;
  const tam=fmtBytes(v.tamanho);
  $('vleg').textContent=`${fmtDia(v.dia)} ${v.hora} · ${NOMES[v.cat]}`+(tam?` · ${tam}`:'');
  $('vant').hidden=idx<0; $('vprox').hidden=idx<0;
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
  if(fotos[0].rotulo===r) r=null;            // clicar no marcado desmarca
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
    else if(e.key==='ArrowLeft'&&vAberta>=0) abrirVideo(vAberta-1);
    else if(e.key==='ArrowRight'&&vAberta>=0) abrirVideo(vAberta+1);
    return;
  }
  if(aberta<0) return;
  if(e.key==='Escape') fechar(); else if(e.key==='ArrowLeft') abrir(aberta-1); else if(e.key==='ArrowRight') abrir(aberta+1);
  else if(e.key==='c') rotular('real'); else if(e.key==='f') rotular('falso');
};
selDia.onchange=filtrar;
document.querySelectorAll('.cat').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('.cat').forEach(x=>x.classList.toggle('on',x===b)); cat=b.dataset.c; filtrar(); });
document.querySelectorAll('.aba').forEach(b=>b.onclick=()=>{
  if(aba===b.dataset.aba) return;
  aba=b.dataset.aba; history.replaceState(null,'',aba==='videos'?'/videos':'/historico');
  atualizaAbas(); filtrar();
});
carregar();
</script></body></html>"""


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
