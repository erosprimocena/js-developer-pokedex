# -*- coding: utf-8 -*-
"""
mascara.py
==========
Geração da máscara de roupa (tronco + braços), sem rosto, pescoço, mãos ou calça.

Dois caminhos:

  modo "mediapipe" (padrão, recomendado)
      Usa o segmentador multiclasse de pessoa do MediaPipe, que separa
      fundo / cabelo / pele do corpo / pele do rosto / ROUPA / acessórios.
      Pegamos só a classe ROUPA e cortamos na linha do quadril (detectada
      pelos pontos de pose) para a calça ficar de fora.

  modo "sam"
      Segment Anything com uma caixa de referência informada por você.
      Útil quando a roupa tem recorte difícil ou o parsing erra.

Em qualquer caso a máscara é salva como PNG editável. Abra no Photoshop /
GIMP / Affinity, corrija com pincel branco (editar) e preto (preservar),
salve por cima e rode de novo com --mascara.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

PASTA_MODELOS = os.path.expanduser("~/.cache/edicao-roupa-ia")

URL_SEGMENTADOR = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
)
URL_POSE = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

# Índices das classes devolvidas pelo segmentador multiclasse do MediaPipe.
CLASSE_FUNDO = 0
CLASSE_CABELO = 1
CLASSE_PELE_CORPO = 2
CLASSE_PELE_ROSTO = 3
CLASSE_ROUPA = 4
CLASSE_ACESSORIOS = 5

# Resolução em que rodamos a segmentação. A máscara é reescalada para a
# resolução cheia depois — ela é grosseira de qualquer jeito e você vai refinar.
LADO_SEGMENTACAO = 1536


@dataclass
class ResultadoMascara:
    mascara: np.ndarray                      # (H, W) uint8, 0 ou 255
    linha_cintura: Optional[int] = None      # y usado para cortar a calça
    linha_ombros: Optional[int] = None
    metodo: str = ""


# ----------------------------------------------------------------------------
# Download preguiçoso dos modelos
# ----------------------------------------------------------------------------

def _baixar_modelo(url: str) -> str:
    os.makedirs(PASTA_MODELOS, exist_ok=True)
    destino = os.path.join(PASTA_MODELOS, os.path.basename(url))
    if not os.path.exists(destino):
        print(f"  baixando modelo: {os.path.basename(url)} ...")
        urllib.request.urlretrieve(url, destino)
    return destino


# ----------------------------------------------------------------------------
# Caminho 1: MediaPipe (human parsing)
# ----------------------------------------------------------------------------

def gerar_por_mediapipe(pixels: np.ndarray,
                        margem_cintura: float = 0.0,
                        incluir_acessorios: bool = False,
                        auto_barra: bool = True,
                        absorver_gola: int = 18) -> ResultadoMascara:
    """
    Segmenta a roupa e devolve só a parte de cima.

    margem_cintura desloca a linha de corte: valores negativos sobem o corte
    (protege mais a calça), positivos descem. É uma fração da altura do torso,
    então funciona igual em qualquer resolução. Ex.: -0.05 sobe 5%.
    """
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError as erro:
        raise RuntimeError(
            "MediaPipe não está instalado. Rode: pip install mediapipe\n"
            "Ou use --modo sam, ou forneça sua própria máscara com --mascara."
        ) from erro

    altura_cheia, largura_cheia = pixels.shape[:2]
    pequena, escala = _reduzir(pixels, LADO_SEGMENTACAO)
    escala_mascara = escala  # raios vêm em px da foto cheia; aqui é reduzida

    # --- segmentação de roupa -------------------------------------------------
    caminho_modelo = _baixar_modelo(URL_SEGMENTADOR)
    opcoes = vision.ImageSegmenterOptions(
        base_options=mp_python.BaseOptions(model_asset_path=caminho_modelo),
        running_mode=vision.RunningMode.IMAGE,
        output_category_mask=True,
    )
    try:
        with vision.ImageSegmenter.create_from_options(opcoes) as segmentador:
            imagem_mp = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=np.ascontiguousarray(pequena))
            saida = segmentador.segment(imagem_mp)
            # O MediaPipe devolve (altura, largura, 1); achatamos para 2D
            # para que todas as operações de máscara fiquem consistentes.
            categorias = np.squeeze(saida.category_mask.numpy_view().copy())
    except OSError as erro:
        # Em Linux "headless" faltam as bibliotecas gráficas que o MediaPipe usa.
        raise RuntimeError(
            f"O MediaPipe não conseguiu carregar suas bibliotecas nativas: {erro}\n"
            "No Linux, instale as dependências de sistema:\n"
            "  sudo apt-get install -y libegl1 libgles2 libgl1 libglib2.0-0\n"
            "No macOS isso não costuma acontecer. Alternativa: use --modo sam, "
            "ou gere a máscara à mão e passe com --mascara."
        ) from erro

    alvo = [CLASSE_ROUPA] + ([CLASSE_ACESSORIOS] if incluir_acessorios else [])
    mascara = np.isin(categorias, alvo).astype(np.uint8) * 255

    # Subtração explícita de pele e cabelo. O argmax já torna as classes
    # exclusivas, mas deixamos explícito: rosto, pescoço e mãos nunca entram.
    protegido = np.isin(categorias,
                        [CLASSE_CABELO, CLASSE_PELE_CORPO, CLASSE_PELE_ROSTO])
    mascara[protegido] = 0

    # --- linha da cintura, via pose ------------------------------------------
    cintura, ombros = _linhas_do_corpo(pequena)
    if cintura is not None:
        if auto_barra:
            mascara, cintura, parecido, ate_linha = _recortar_na_barra(
                pequena, mascara, cintura, ombros, margem=margem_cintura)
            if absorver_gola > 0:
                antes = int((mascara > 0).sum())
                mascara = _absorver_resto_da_peca(
                    mascara, parecido, categorias, ate_linha,
                    raio=int(absorver_gola * escala_mascara))
                ganho = int((mascara > 0).sum()) - antes
                if ganho > 0:
                    print(f"  gola/punhos recuperados: +{ganho} px de roupa "
                          f"que a segmentação tinha deixado de fora")
        else:
            # Modo simples: corte reto no quadril, com o ajuste manual.
            torso = (cintura - ombros) if ombros else int(pequena.shape[0] * 0.30)
            cintura = int(np.clip(cintura + margem_cintura * torso,
                                  0, pequena.shape[0] - 1))
            mascara[cintura:, :] = 0

    # --- limpeza e volta para a resolução cheia -------------------------------
    mascara = _limpar(mascara)
    mascara = cv2.resize(mascara, (largura_cheia, altura_cheia),
                         interpolation=cv2.INTER_LINEAR)
    mascara = np.where(mascara > 127, np.uint8(255), np.uint8(0))

    return ResultadoMascara(
        mascara=mascara,
        linha_cintura=int(cintura / escala) if cintura is not None else None,
        linha_ombros=int(ombros / escala) if ombros is not None else None,
        metodo="mediapipe",
    )


def _recortar_na_barra(pequena: np.ndarray, mascara: np.ndarray,
                       cintura: int, ombros: Optional[int],
                       margem: float = 0.0,
                       limite_cor: float = 24.0,
                       fracao_maxima: float = 0.32
                       ) -> Tuple[np.ndarray, int, Optional[np.ndarray], int]:
    """
    Separa a peça de cima da calça pela QUEBRA DE COR, não por uma linha reta.

    Por que não uma linha reta: a barra de uma camisa quase nunca é
    horizontal — ela sobe de um lado, desce do outro, e acompanha a postura.
    Cortar reto no ponto do quadril deixa uma faixa da roupa antiga aparecendo
    por baixo da roupa nova. É o erro clássico desse tipo de composição.

    Como funciona aqui:
      1. mede a cor média da roupa numa faixa logo ACIMA do quadril
         (isso é a peça de cima, com certeza);
      2. abaixo do quadril, mantém na máscara só os pixels de roupa cuja cor
         ainda bate com essa referência — a barra curva sai de graça;
      3. exige que esses pixels estejam LIGADOS ao tronco, para não capturar
         sapato escuro ou sombra solta lá embaixo;
      4. trava tudo num limite máximo de descida, para o caso de a roupa de
         cima e a calça terem a mesma cor (aí nenhuma cor separa as duas).

    A distância de cor é medida em CIE Lab, que acompanha a percepção humana
    melhor que RGB — assim o mesmo limite serve para roupa clara e escura.

    Devolve (máscara refinada, linha limite usada).
    """
    altura = pequena.shape[0]
    cintura = int(np.clip(cintura, 1, altura - 1))

    if ombros is not None and cintura > ombros:
        torso = cintura - ombros
        # Referência medida no MEIO do torso: ali é a peça de cima com
        # certeza, longe da gola e longe da barra.
        ref_topo = ombros + int(torso * 0.25)
        ref_base = ombros + int(torso * 0.60)
    else:
        torso = int(altura * 0.30)
        ref_topo, ref_base = max(0, cintura - 120), max(1, cintura - 60)

    # A partir daqui para baixo é zona de dúvida: pode ser peça de cima,
    # pode ser calça. A barra de uma camisa é torta, sobe de um lado e desce
    # do outro, então essa zona precisa começar bem acima do quadril.
    zona_duvida = ref_base

    # Até onde é aceitável descer, com o ajuste manual do usuário embutido.
    limite = cintura + int(torso * fracao_maxima) + int(torso * margem)
    limite = int(np.clip(limite, zona_duvida + 1, altura))

    faixa = mascara[ref_topo:ref_base] > 0
    if faixa.sum() < 50:
        # Roupa de menos para medir a cor: corta reto e segue o jogo.
        refinada = mascara.copy()
        refinada[limite:, :] = 0
        return refinada, limite, None, ref_topo

    lab = cv2.cvtColor(pequena, cv2.COLOR_RGB2LAB).astype(np.float32)
    referencia = np.median(lab[ref_topo:ref_base][faixa], axis=0)

    # Distância de cor com a luminância pesada de forma ASSIMÉTRICA.
    #
    # Motivo: sombra escurece a roupa sem mudar o matiz. A parte da peça que
    # cai na sombra do braço fica muito mais escura que a referência, e uma
    # distância Lab comum a expulsaria da máscara — abrindo um buraco por onde
    # a roupa antiga reapareceria.
    #
    # Então ficar MAIS ESCURO quase não conta (ainda é a mesma peça, na
    # sombra), enquanto ficar MAIS CLARO conta quase inteiro (é a calça clara,
    # outra peça). Matiz e saturação (a, b) pesam sempre por completo.
    delta = lab - referencia
    delta_l = np.where(delta[:, :, 0] < 0,
                       delta[:, :, 0] * 0.35,    # sombra: peso baixo
                       delta[:, :, 0] * 0.90)    # mais claro: peso alto
    distancia = np.sqrt(delta_l ** 2
                        + delta[:, :, 1] ** 2
                        + delta[:, :, 2] ** 2)
    parecido = (distancia <= limite_cor)

    refinada = mascara.copy()
    refinada[limite:, :] = 0                        # trava dura
    zona = slice(zona_duvida, limite)
    refinada[zona] = np.where(parecido[zona] & (mascara[zona] > 0),
                              np.uint8(255), np.uint8(0))

    # O filtro de cor deixa a borda serrilhada e abre furos de poucos pixels;
    # um fechamento morfológico resolve sem mexer no formato geral.
    nucleo_zona = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    refinada[zona] = cv2.morphologyEx(refinada[zona], cv2.MORPH_CLOSE, nucleo_zona)

    # Mantém só o que continua grudado no tronco (acima da zona de dúvida).
    quantidade, rotulos = cv2.connectedComponents((refinada > 0).astype(np.uint8))
    if quantidade > 1:
        topo = refinada[:zona_duvida]
        ligados = set(np.unique(rotulos[:zona_duvida][topo > 0]).tolist())
        ligados.discard(0)
        if ligados:
            refinada = np.where(np.isin(rotulos, list(ligados)),
                                np.uint8(255), np.uint8(0))

    return refinada, limite, parecido, ref_topo

    lab = cv2.cvtColor(pequena, cv2.COLOR_RGB2LAB).astype(np.float32)
    referencia = np.median(lab[inicio_faixa:cintura][faixa], axis=0)
    parecido = (np.linalg.norm(lab - referencia, axis=2) <= limite_cor)

    refinada = mascara.copy()
    refinada[limite:, :] = 0                       # trava dura
    faixa_duvidosa = slice(cintura, limite)        # zona onde a barra está
    refinada[faixa_duvidosa] = np.where(
        parecido[faixa_duvidosa] & (mascara[faixa_duvidosa] > 0),
        np.uint8(255), np.uint8(0))

    # Mantém só o que continua grudado no tronco (acima do quadril).
    quantidade, rotulos = cv2.connectedComponents((refinada > 0).astype(np.uint8))
    if quantidade > 1:
        ligados = set(np.unique(rotulos[:cintura][refinada[:cintura] > 0]).tolist())
        ligados.discard(0)
        if ligados:
            refinada = np.where(np.isin(rotulos, list(ligados)),
                                np.uint8(255), np.uint8(0))

    return refinada, limite, parecido, ref_topo


def _absorver_resto_da_peca(mascara: np.ndarray, parecido: np.ndarray,
                            categorias: np.ndarray, ate_linha: int,
                            raio: int) -> np.ndarray:
    """
    Puxa para dentro da máscara pedaços da MESMA peça que a segmentação
    deixou de fora — na prática, quase sempre a gola.

    O segmentador erra justamente onde a roupa escura encosta em fundo escuro:
    ele corta o colarinho. Se a máscara parar ali, o colarinho da polo
    sobrevive à edição e fica um anel fantasma em volta da gola careca nova.

    A regra para absorver um pixel vizinho é tripla:
      • estar a poucos pixels da máscara atual (cresce devagar, não salta);
      • ter a cor da peça (mesmo teste de cor usado para achar a barra);
      • NÃO ser pele nem cabelo — essa é a trava que protege rosto e pescoço.

    O crescimento é feito em passos pequenos e repetidos, para a máscara
    conseguir contornar a gola sem atravessar o pescoço de um salto.
    """
    if parecido is None or raio <= 0:
        return mascara

    protegido = np.isin(categorias, [CLASSE_CABELO, CLASSE_PELE_CORPO,
                                     CLASSE_PELE_ROSTO])

    # Só na metade de cima: a gola é o alvo, e assim não há risco de a
    # máscara escorregar para baixo, em direção à calça.
    regiao = np.zeros_like(mascara, dtype=bool)
    regiao[:max(1, ate_linha)] = True

    atual = mascara.copy()
    passo = max(2, raio // 3)
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (passo * 2 + 1,) * 2)

    for _ in range(3):
        banda = (cv2.dilate(atual, nucleo) > 0) & (atual == 0)
        novos = banda & parecido & ~protegido & regiao
        if not novos.any():
            break
        atual[novos] = 255

    return atual


def _linhas_do_corpo(pixels: np.ndarray) -> Tuple[Optional[int], Optional[int]]:
    """Devolve (y do quadril, y dos ombros) em pixels, ou (None, None)."""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError:
        return None, None

    try:
        caminho = _baixar_modelo(URL_POSE)
        opcoes = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=caminho),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
        )
        with vision.PoseLandmarker.create_from_options(opcoes) as detector:
            imagem_mp = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=np.ascontiguousarray(pixels))
            resultado = detector.detect(imagem_mp)
        if not resultado.pose_landmarks:
            return None, None

        pontos = resultado.pose_landmarks[0]
        altura = pixels.shape[0]
        # 11/12 = ombros, 23/24 = quadris (convenção do MediaPipe Pose)
        ombros = int((pontos[11].y + pontos[12].y) / 2 * altura)
        quadris = int((pontos[23].y + pontos[24].y) / 2 * altura)
        return quadris, ombros
    except Exception as erro:  # pose é um extra; não pode derrubar o processo
        print(f"  aviso: não consegui detectar a pose ({erro}). "
              f"A calça não será cortada automaticamente — revise a máscara.")
        return None, None


# ----------------------------------------------------------------------------
# Caminho 2: Segment Anything (SAM)
# ----------------------------------------------------------------------------

def gerar_por_sam(pixels: np.ndarray, checkpoint: str,
                  caixa: Tuple[int, int, int, int],
                  tipo_modelo: str = "vit_h") -> ResultadoMascara:
    """
    Segmenta usando SAM com uma caixa de referência (x1,y1,x2,y2) em pixels.
    Desenhe a caixa em volta do tronco+braços, sem pegar a calça.
    """
    try:
        import torch
        from segment_anything import SamPredictor, sam_model_registry
    except ImportError as erro:
        raise RuntimeError(
            "SAM não instalado. Rode:\n"
            "  pip install torch segment-anything\n"
            "e baixe o checkpoint em "
            "https://github.com/facebookresearch/segment-anything#model-checkpoints"
        ) from erro

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    modelo = sam_model_registry[tipo_modelo](checkpoint=checkpoint).to(dispositivo)
    preditor = SamPredictor(modelo)

    pequena, escala = _reduzir(pixels, LADO_SEGMENTACAO)
    preditor.set_image(pequena)

    caixa_reduzida = np.array([[int(v * escala) for v in caixa]])
    mascaras, pontuacoes, _ = preditor.predict(box=caixa_reduzida,
                                               multimask_output=True)
    melhor = mascaras[int(np.argmax(pontuacoes))].astype(np.uint8) * 255

    melhor = _limpar(melhor)
    altura, largura = pixels.shape[:2]
    melhor = cv2.resize(melhor, (largura, altura), interpolation=cv2.INTER_LINEAR)
    melhor = np.where(melhor > 127, np.uint8(255), np.uint8(0))

    return ResultadoMascara(mascara=melhor, metodo="sam")


# ----------------------------------------------------------------------------
# Utilitários
# ----------------------------------------------------------------------------

def _reduzir(pixels: np.ndarray, lado_maximo: int) -> Tuple[np.ndarray, float]:
    """Reduz para acelerar a segmentação. Devolve (imagem8bits, fator)."""
    altura, largura = pixels.shape[:2]
    escala = min(1.0, lado_maximo / max(altura, largura))

    oito_bits = pixels
    if pixels.dtype == np.uint16:
        oito_bits = (pixels.astype(np.uint32) // 257).astype(np.uint8)

    if escala < 1.0:
        oito_bits = cv2.resize(
            oito_bits, (int(largura * escala), int(altura * escala)),
            interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(oito_bits), escala


def _limpar(mascara: np.ndarray) -> np.ndarray:
    """Fecha buracos pequenos e descarta ilhas soltas de segmentação."""
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, nucleo)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, nucleo)

    quantidade, rotulos, estatisticas, _ = cv2.connectedComponentsWithStats(
        (mascara > 0).astype(np.uint8), connectivity=8)
    if quantidade > 1:
        # Mantém só o maior componente (o corpo) e o que tiver área relevante.
        areas = estatisticas[1:, cv2.CC_STAT_AREA]
        maior = int(np.argmax(areas)) + 1
        limite = areas.max() * 0.05
        manter = {maior} | {i + 1 for i, a in enumerate(areas) if a >= limite}
        mascara = np.where(np.isin(rotulos, list(manter)),
                           np.uint8(255), np.uint8(0))
    return mascara


def salvar_mascara(mascara: np.ndarray, caminho: str) -> str:
    """Salva como PNG de 8 bits, pronto para você editar à mão."""
    os.makedirs(os.path.dirname(os.path.abspath(caminho)), exist_ok=True)
    cv2.imwrite(caminho, mascara)
    return caminho


def carregar_mascara(caminho: str, altura: int, largura: int) -> np.ndarray:
    """Lê uma máscara editada à mão e garante tamanho e binarização."""
    mascara = cv2.imread(caminho, cv2.IMREAD_GRAYSCALE)
    if mascara is None:
        raise FileNotFoundError(f"Não consegui abrir a máscara: {caminho}")
    if mascara.shape != (altura, largura):
        print(f"  aviso: máscara {mascara.shape[::-1]} != foto {(largura, altura)}; "
              f"reescalando.")
        mascara = cv2.resize(mascara, (largura, altura),
                             interpolation=cv2.INTER_NEAREST)
    return np.where(mascara > 127, np.uint8(255), np.uint8(0))


def gerar_previa(pixels: np.ndarray, mascara: np.ndarray, caminho: str,
                 lado_maximo: int = 1400) -> str:
    """
    Salva uma prévia com a máscara em vermelho por cima da foto.
    Serve para conferir o recorte antes de gastar crédito de API.
    """
    pequena, escala = _reduzir(pixels, lado_maximo)
    mascara_pequena = cv2.resize(mascara, pequena.shape[:2][::-1],
                                 interpolation=cv2.INTER_NEAREST)

    sobreposicao = pequena.copy()
    sobreposicao[mascara_pequena > 0] = (
        0.45 * sobreposicao[mascara_pequena > 0] + 0.55 * np.array([255, 40, 40])
    ).astype(np.uint8)

    contornos, _ = cv2.findContours(mascara_pequena, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(sobreposicao, contornos, -1, (255, 255, 0), 2)

    os.makedirs(os.path.dirname(os.path.abspath(caminho)), exist_ok=True)
    cv2.imwrite(caminho, cv2.cvtColor(sobreposicao, cv2.COLOR_RGB2BGR))
    return caminho
