# -*- coding: utf-8 -*-
"""
composicao.py
=============
Núcleo de FIDELIDADE do projeto.

Este módulo é o que garante a regra principal: nada fora da máscara muda.
A estratégia não confia em nenhuma API de IA (nenhuma delas respeita máscara
pixel a pixel). Em vez disso:

  1. a IA gera livremente dentro de um recorte;
  2. aqui nós jogamos fora tudo que a IA fez FORA da máscara;
  3. e recompomos: fora = original exato (mesmos bits), dentro = IA.

Tudo que envolve carregar, salvar, perfil ICC, profundidade de bits,
suavização de borda (feather) e prova de diferença (diff) vive aqui.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

# PIL recusa imagens muito grandes por padrão (proteção contra "decompression bomb").
# Como trabalhamos com arquivos de câmera em resolução máxima, liberamos o limite.
Image.MAX_IMAGE_PIXELS = None

# Tag TIFF padrão que guarda o perfil de cor ICC embutido.
TAG_ICC_TIFF = 34675


# ----------------------------------------------------------------------------
# Estrutura que carrega a imagem + seus metadados de cor
# ----------------------------------------------------------------------------

@dataclass
class ImagemFiel:
    """Uma imagem junto com tudo que precisamos para devolvê-la idêntica."""

    pixels: np.ndarray              # (H, W, 3) uint8 ou uint16, RGB
    icc: Optional[bytes] = None     # perfil de cor ICC original (bytes crus)
    origem: str = ""                # caminho do arquivo de onde veio
    extras: dict = field(default_factory=dict)

    @property
    def bits(self) -> int:
        return 16 if self.pixels.dtype == np.uint16 else 8

    @property
    def maximo(self) -> int:
        """Valor máximo possível por canal (255 ou 65535)."""
        return 65535 if self.bits == 16 else 255

    @property
    def altura(self) -> int:
        return self.pixels.shape[0]

    @property
    def largura(self) -> int:
        return self.pixels.shape[1]


# ----------------------------------------------------------------------------
# Leitura
# ----------------------------------------------------------------------------

def carregar(caminho: str) -> ImagemFiel:
    """
    Carrega TIFF/PNG/JPEG preservando profundidade de bits e perfil ICC.

    TIFF de 16 bits (o caso ideal, exportado do RAW) passa pelo tifffile,
    porque o PIL não lê TIFF RGB de 16 bits de forma confiável.
    """
    ext = os.path.splitext(caminho)[1].lower()

    if ext in (".tif", ".tiff"):
        return _carregar_tiff(caminho)
    return _carregar_pil(caminho)


def _carregar_tiff(caminho: str) -> ImagemFiel:
    import tifffile

    with tifffile.TiffFile(caminho) as tf:
        pagina = tf.pages[0]
        pixels = pagina.asarray()
        icc = None
        tag = pagina.tags.get(TAG_ICC_TIFF)
        if tag is not None:
            valor = tag.value
            icc = bytes(valor) if not isinstance(valor, bytes) else valor

    pixels = _normalizar_canais(pixels)
    return ImagemFiel(pixels=pixels, icc=icc, origem=caminho)


def _carregar_pil(caminho: str) -> ImagemFiel:
    with Image.open(caminho) as im:
        icc = im.info.get("icc_profile")
        # Converte só se for realmente necessário (CMYK, paleta, escala de cinza).
        if im.mode not in ("RGB", "RGBA", "I;16"):
            im = im.convert("RGB")
        elif im.mode == "RGBA":
            im = im.convert("RGB")
        pixels = np.array(im)

    pixels = _normalizar_canais(pixels)
    return ImagemFiel(pixels=pixels, icc=icc, origem=caminho)


def _normalizar_canais(pixels: np.ndarray) -> np.ndarray:
    """Garante um array (H, W, 3) RGB em uint8 ou uint16."""
    if pixels.ndim == 2:  # escala de cinza -> replica para 3 canais
        pixels = np.stack([pixels] * 3, axis=-1)
    if pixels.shape[2] == 4:  # descarta alfa, não usamos aqui
        pixels = pixels[:, :, :3]
    if pixels.dtype not in (np.uint8, np.uint16):
        # Float ou outro formato exótico: normaliza para 16 bits sem perder faixa.
        pixels = np.clip(pixels, 0, 1) if pixels.max() <= 1.0 else pixels / pixels.max()
        pixels = (pixels * 65535.0).round().astype(np.uint16)
    return np.ascontiguousarray(pixels)


# ----------------------------------------------------------------------------
# Escrita
# ----------------------------------------------------------------------------

def salvar(imagem: ImagemFiel, caminho: str, bits: Optional[int] = None) -> str:
    """
    Salva sem perdas, sem recompressão e sem tocar em cor.

    bits=16 -> TIFF 16 bits (padrão recomendado) ou PNG 16 bits
    bits=8  -> PNG 8 bits

    Quando o destino é PNG de 16 bits, o ICC não cabe no arquivo pela via do
    OpenCV: gravamos o perfil ao lado, como arquivo .icc, e avisamos.
    """
    bits = bits or imagem.bits
    pixels = _converter_bits(imagem.pixels, bits)
    ext = os.path.splitext(caminho)[1].lower()
    os.makedirs(os.path.dirname(os.path.abspath(caminho)), exist_ok=True)

    if ext in (".tif", ".tiff"):
        _salvar_tiff(pixels, caminho, imagem.icc)
    elif ext == ".png" and bits == 16:
        # OpenCV espera BGR e grava PNG de 16 bits sem perdas.
        cv2.imwrite(caminho, cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if imagem.icc:
            with open(caminho + ".icc", "wb") as f:
                f.write(imagem.icc)
    elif ext == ".png":
        Image.fromarray(pixels).save(caminho, format="PNG", compress_level=1,
                                     icc_profile=imagem.icc)
    else:
        raise ValueError(
            f"Extensão '{ext}' não é sem perdas. Use .tif, .tiff ou .png."
        )
    return caminho


def _salvar_tiff(pixels: np.ndarray, caminho: str, icc: Optional[bytes]) -> None:
    """Grava TIFF sem perdas, reinjetando o perfil ICC como tag 34675."""
    import tifffile

    extratags = []
    if icc:
        # (código da tag, tipo BYTE=1, contagem, valor, escrever uma vez só)
        extratags.append((TAG_ICC_TIFF, 1, len(icc), icc, True))

    tifffile.imwrite(
        caminho,
        pixels,
        photometric="rgb",
        compression="zlib",   # compressão SEM perdas
        extratags=extratags,
    )


def _converter_bits(pixels: np.ndarray, bits: int) -> np.ndarray:
    """
    Converte profundidade de bits de forma exata e reversível.

    8 -> 16 usa v * 257, que mapeia 255 em 65535 sem distorcer a curva.
    16 -> 8 perde informação, então só fazemos quando explicitamente pedido.
    """
    atual = 16 if pixels.dtype == np.uint16 else 8
    if atual == bits:
        return pixels
    if bits == 16:
        return (pixels.astype(np.uint16) * 257)
    return (pixels.astype(np.uint32) // 257).astype(np.uint8)


# ----------------------------------------------------------------------------
# Máscara: suavização de borda contida (feather)
# ----------------------------------------------------------------------------

def alfa_com_feather(mascara: np.ndarray, raio: int) -> np.ndarray:
    """
    Transforma a máscara binária num alfa suave SEM vazar para fora dela.

    Esse é o detalhe que normalmente estraga esse tipo de composição: um blur
    simples espalha a máscara para os dois lados e começa a alterar pixels que
    deveriam ser intocados. Aqui a rampa é construída para dentro:

      1. ERODE a máscara pelo raio do feather;
      2. aplica o blur gaussiano na versão erodida;
      3. zera à força tudo que estava fora da máscara original.

    Resultado: alfa = 0 em 100% dos pixels externos, com transição macia na
    borda interna. A garantia de fidelidade vira consequência matemática.
    """
    mascara = _para_binaria(mascara)
    if raio <= 0:
        return mascara

    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (raio * 2 + 1,) * 2)
    erodida = cv2.erode(mascara, nucleo)

    tamanho = int(raio) * 2 + 1
    suave = cv2.GaussianBlur(erodida, (tamanho, tamanho), raio)

    suave[mascara == 0] = 0  # trava de segurança: nada vaza para fora
    return suave


def dilatar(mascara: np.ndarray, pixels: int) -> np.ndarray:
    """Expande a máscara (usado no passe da jaqueta, que precisa de volume)."""
    if pixels <= 0:
        return _para_binaria(mascara)
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pixels * 2 + 1,) * 2)
    return cv2.dilate(_para_binaria(mascara), nucleo)


def _para_binaria(mascara: np.ndarray) -> np.ndarray:
    if mascara.ndim == 3:
        mascara = mascara[:, :, 0]
    if mascara.dtype != np.uint8:
        mascara = mascara.astype(np.uint8)
    return np.where(mascara > 127, np.uint8(255), np.uint8(0))


def caixa_da_mascara(mascara: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Retorna (x1, y1, x2, y2) da área branca da máscara, ou None se vazia."""
    ys, xs = np.where(_para_binaria(mascara) > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


# ----------------------------------------------------------------------------
# Composição final
# ----------------------------------------------------------------------------

def compor(original: ImagemFiel, gerado: np.ndarray, alfa: np.ndarray) -> ImagemFiel:
    """
    Mistura original e gerado usando o alfa suave.

    Onde alfa == 0 copiamos o byte original diretamente, sem passar por conta
    nenhuma. Isso elimina até o risco teórico de arredondamento de ponto
    flutuante alterar um valor.
    """
    assert original.pixels.shape == gerado.shape, "resoluções incompatíveis"

    if gerado.dtype != original.pixels.dtype:
        gerado = _converter_bits(gerado, original.bits)

    a = (alfa.astype(np.float32) / 255.0)[:, :, None]

    misturado = (original.pixels.astype(np.float32) * (1.0 - a)
                 + gerado.astype(np.float32) * a)
    misturado = np.clip(np.rint(misturado), 0, original.maximo).astype(original.pixels.dtype)

    # Trava final: fora da máscara, cópia literal do original.
    fora = (alfa == 0)
    misturado[fora] = original.pixels[fora]

    return ImagemFiel(pixels=misturado, icc=original.icc, origem=original.origem)


def encaixar_recorte(original: ImagemFiel, recorte: np.ndarray,
                     caixa: Tuple[int, int, int, int]) -> np.ndarray:
    """
    Devolve um quadro inteiro do tamanho do original com o recorte gerado
    pela IA colado na posição certa (e o original no resto).
    """
    x1, y1, x2, y2 = caixa
    quadro = original.pixels.copy()

    destino_w, destino_h = x2 - x1, y2 - y1
    if recorte.shape[:2] != (destino_h, destino_w):
        # Lanczos preserva melhor a microtextura ao voltar para a resolução cheia.
        recorte = cv2.resize(recorte, (destino_w, destino_h),
                             interpolation=cv2.INTER_LANCZOS4)

    recorte = _converter_bits(recorte, original.bits)
    quadro[y1:y2, x1:x2] = recorte
    return quadro


# ----------------------------------------------------------------------------
# Prova de fidelidade (diff)
# ----------------------------------------------------------------------------

def relatorio_fidelidade(original: ImagemFiel, final: ImagemFiel,
                         mascara: np.ndarray, pasta_saida: str,
                         prefixo: str = "diff", ganho: int = 20) -> dict:
    """
    Gera a prova de que a área fora da máscara não mudou.

    Escreve três arquivos:
      <prefixo>_amplificado.png  -> diferença global multiplicada (mostra o que mudou)
      <prefixo>_fora_mascara.png -> diferença SÓ fora da máscara (tem que ser preto puro)
      <prefixo>_relatorio.json   -> números auditáveis

    Devolve o dicionário do relatório. 'aprovado' é False se qualquer pixel
    externo divergir — e o script principal trata isso como erro fatal.
    """
    os.makedirs(pasta_saida, exist_ok=True)

    # O passe 2 recebe como base um arquivo já salvo em 16 bits, enquanto o
    # original pode ser um JPEG de 8 bits. Comparar os dois crus daria uma
    # diferença falsa de 257x em cada pixel. Então igualamos a escala antes:
    # a conversão 8 -> 16 é exata (x257), logo a comparação continua estrita.
    bits_comparacao = max(original.bits, final.bits)
    pixels_originais = _converter_bits(original.pixels, bits_comparacao)
    pixels_finais = _converter_bits(final.pixels, bits_comparacao)

    a = pixels_originais.astype(np.int64)
    b = pixels_finais.astype(np.int64)
    diferenca = np.abs(a - b)

    binaria = _para_binaria(mascara)
    fora = (binaria == 0)    # mapa 2D (H, W); indexa o array 3D linha a linha
    dentro = ~fora

    diff_fora = diferenca[fora]
    diff_dentro = diferenca[dentro]

    pixels_alterados_fora = int(np.count_nonzero(diferenca.max(axis=2)[fora]))

    relatorio = {
        "arquivo_original": original.origem,
        "arquivo_final": final.origem,
        "resolucao": [original.largura, original.altura],
        "profundidade_bits_original": original.bits,
        "profundidade_bits_final": final.bits,
        "comparacao_feita_em_bits": bits_comparacao,
        "icc": ("preservado" if final.icc == original.icc else "PERDIDO")
               if original.icc else "o original não tinha perfil embutido",
        "icc_bytes": len(original.icc) if original.icc else 0,
        "pixels_fora_da_mascara": int(fora.sum()),
        "pixels_alterados_fora_da_mascara": pixels_alterados_fora,
        "diferenca_maxima_fora_da_mascara": int(diff_fora.max()) if diff_fora.size else 0,
        "soma_das_diferencas_fora_da_mascara": int(diff_fora.sum()) if diff_fora.size else 0,
        "diferenca_maxima_dentro_da_mascara": int(diff_dentro.max()) if diff_dentro.size else 0,
        "area_editada_percentual": round(100.0 * dentro.sum() / dentro.size, 3),
        "aprovado": pixels_alterados_fora == 0,
    }

    # Visualizações em 8 bits (são só provas visuais, não entram no arquivo final).
    escala = 257 if bits_comparacao == 16 else 1
    visual = np.clip(diferenca / escala * ganho, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(pasta_saida, f"{prefixo}_amplificado.png"),
                cv2.cvtColor(visual, cv2.COLOR_RGB2BGR))

    visual_fora = visual.copy()
    visual_fora[dentro] = 0
    cv2.imwrite(os.path.join(pasta_saida, f"{prefixo}_fora_mascara.png"),
                cv2.cvtColor(visual_fora, cv2.COLOR_RGB2BGR))

    with open(os.path.join(pasta_saida, f"{prefixo}_relatorio.json"), "w",
              encoding="utf-8") as f:
        json.dump(relatorio, f, indent=2, ensure_ascii=False)

    return relatorio


# ----------------------------------------------------------------------------
# Extra opcional: casar a granulação dentro da máscara
# ----------------------------------------------------------------------------

def casar_granulacao(original: ImagemFiel, composto: ImagemFiel,
                     mascara: np.ndarray, forca: float = 1.0) -> ImagemFiel:
    """
    OPCIONAL (desligado por padrão, via --casar-grao).

    A IA devolve imagem limpa demais: sem o ruído do sensor, a roupa nova
    "flutua" sobre a foto. Aqui medimos o desvio padrão do ruído de alta
    frequência numa faixa do ORIGINAL vizinha à máscara e reinjetamos ruído
    monocromático equivalente APENAS dentro da máscara.

    Não é um filtro estético: é casamento técnico de textura para a emenda
    sumir. Fora da máscara continua intocado.
    """
    binaria = _para_binaria(mascara)
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    anel = cv2.dilate(binaria, nucleo) & ~binaria  # faixa de referência ao redor
    if anel.sum() == 0:
        return composto

    # Mesma armadilha do diff: medir o ruído num original de 8 bits e aplicá-lo
    # numa imagem de 16 bits daria um grão 257x fraco demais (invisível).
    referencia = _converter_bits(original.pixels, composto.bits)
    cinza = cv2.cvtColor(referencia, cv2.COLOR_RGB2GRAY).astype(np.float32)
    alta_frequencia = cinza - cv2.GaussianBlur(cinza, (0, 0), 1.2)
    sigma = float(np.std(alta_frequencia[anel > 0])) * forca
    if sigma <= 0:
        return composto

    gerador = np.random.default_rng(12345)  # semente fixa = resultado reproduzível
    ruido = gerador.normal(0.0, sigma, size=composto.pixels.shape[:2]).astype(np.float32)

    saida = composto.pixels.astype(np.float32)
    aplicar = (binaria > 0)
    saida[aplicar] += ruido[:, :, None].repeat(3, axis=2)[aplicar]
    saida = np.clip(np.rint(saida), 0, composto.maximo).astype(composto.pixels.dtype)

    saida[~aplicar] = composto.pixels[~aplicar]  # trava de segurança de novo
    return ImagemFiel(pixels=saida, icc=composto.icc, origem=composto.origem)
