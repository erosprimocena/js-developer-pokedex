# -*- coding: utf-8 -*-
"""
provedores.py
=============
Adaptadores para as APIs de inpainting. Todos expõem a mesma função:

    gerar(imagem_png, mascara_png, prompt, n, ...) -> list[bytes]

IMPORTANTE — leia isto antes de confiar em qualquer uma delas:

Nenhuma dessas APIs respeita máscara pixel a pixel.
  • A gpt-image trabalha a máscara em blocos de ~16x16 e frequentemente
    altera regiões vizinhas (ou regenera a imagem quase inteira).
  • A Stability respeita melhor, mas ainda suaviza e expande a borda.
  • O Gemini não tem parâmetro de máscara nenhum.

Por isso o resultado delas é tratado aqui como MATÉRIA-PRIMA, não como
imagem final. A fidelidade é imposta depois, em composicao.py, recompondo
os pixels originais fora da máscara. É o que torna a garantia possível.

Chaves de API, por variável de ambiente:
    OPENAI_API_KEY      /  STABILITY_API_KEY  /  GEMINI_API_KEY
"""

from __future__ import annotations

import base64
import io
import os
import random
import time
from typing import Callable, List, Optional

import numpy as np
import requests
from PIL import Image

TEMPO_LIMITE = 300          # segundos por requisição
TENTATIVAS = 4              # repetições em erro temporário (429 / 5xx)


class ErroProvedor(RuntimeError):
    """Erro vindo da API de geração."""


# ----------------------------------------------------------------------------
# Conversões auxiliares
# ----------------------------------------------------------------------------

def array_para_png(pixels: np.ndarray) -> bytes:
    """Converte RGB (uint8/uint16) para PNG 8 bits, que é o que as APIs aceitam."""
    if pixels.dtype == np.uint16:
        pixels = (pixels.astype(np.uint32) // 257).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def png_para_array(dados: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(dados)) as im:
        return np.array(im.convert("RGB"))


def mascara_estilo_openai(mascara: np.ndarray, pixels: np.ndarray) -> bytes:
    """
    Formato da OpenAI: PNG RGBA onde o ALFA TRANSPARENTE marca o que editar.
    Ou seja, alfa = 0 dentro da máscara, 255 fora.
    """
    if pixels.dtype == np.uint16:
        pixels = (pixels.astype(np.uint32) // 257).astype(np.uint8)
    alfa = np.where(mascara > 127, np.uint8(0), np.uint8(255))
    rgba = np.dstack([pixels, alfa])
    buffer = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buffer, format="PNG")
    return buffer.getvalue()


def mascara_estilo_stability(mascara: np.ndarray) -> bytes:
    """Formato da Stability: tons de cinza, BRANCO = repintar, PRETO = manter."""
    buffer = io.BytesIO()
    Image.fromarray(np.where(mascara > 127, np.uint8(255), np.uint8(0)),
                    mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def _com_retentativa(funcao: Callable[[], requests.Response]) -> requests.Response:
    """Repete em 429/5xx com espera crescente. Erro de requisição não repete."""
    espera = 4.0
    ultimo = None
    for tentativa in range(1, TENTATIVAS + 1):
        resposta = funcao()
        if resposta.status_code < 400:
            return resposta
        ultimo = resposta
        if resposta.status_code in (429, 500, 502, 503, 504) and tentativa < TENTATIVAS:
            print(f"    HTTP {resposta.status_code}; nova tentativa em {espera:.0f}s "
                  f"({tentativa}/{TENTATIVAS - 1})")
            time.sleep(espera)
            espera *= 2
            continue
        break
    raise ErroProvedor(
        f"HTTP {ultimo.status_code}: {ultimo.text[:600] if ultimo is not None else '?'}"
    )


def _chave(variavel: str) -> str:
    valor = os.environ.get(variavel, "").strip()
    if not valor:
        raise ErroProvedor(
            f"Variável de ambiente {variavel} não definida.\n"
            f"  export {variavel}='sua-chave-aqui'"
        )
    return valor


# ----------------------------------------------------------------------------
# OpenAI — /v1/images/edits  (gpt-image-1 e similares)
# ----------------------------------------------------------------------------

ENDPOINT_OPENAI = "https://api.openai.com/v1/images/edits"


def gerar_openai(imagem_png: bytes, mascara_png: bytes, prompt: str,
                 n: int = 4, tamanho: str = "1024x1536",
                 modelo: str = "gpt-image-1",
                 alta_fidelidade: bool = True, **_) -> List[bytes]:
    """
    Gera n variações numa única chamada (a API aceita n até 10).

    input_fidelity='high' faz o modelo preservar melhor o que já existe na
    imagem — importante aqui, porque queremos que a pele, a luz e o fundo
    dentro do recorte continuem coerentes. Nem todos os modelos aceitam o
    parâmetro; se a API reclamar, repetimos sem ele automaticamente.
    """
    cabecalhos = {"Authorization": f"Bearer {_chave('OPENAI_API_KEY')}"}

    def montar(com_fidelidade: bool):
        arquivos = {
            "image": ("imagem.png", imagem_png, "image/png"),
            "mask": ("mascara.png", mascara_png, "image/png"),
        }
        campos = {
            "model": modelo,
            "prompt": prompt,
            "n": str(n),
            "size": tamanho,
            "quality": "high",
            "output_format": "png",
        }
        if com_fidelidade:
            campos["input_fidelity"] = "high"
        return arquivos, campos

    for com_fidelidade in ([True, False] if alta_fidelidade else [False]):
        arquivos, campos = montar(com_fidelidade)
        try:
            resposta = _com_retentativa(lambda: requests.post(
                ENDPOINT_OPENAI, headers=cabecalhos, files=arquivos,
                data=campos, timeout=TEMPO_LIMITE))
        except ErroProvedor as erro:
            if com_fidelidade and "input_fidelity" in str(erro):
                print("    modelo não aceita input_fidelity; repetindo sem o parâmetro")
                continue
            raise
        corpo = resposta.json()
        return [base64.b64decode(item["b64_json"]) for item in corpo["data"]]

    raise ErroProvedor("Falha ao chamar a OpenAI.")


# ----------------------------------------------------------------------------
# Stability AI — /v2beta/stable-image/edit/inpaint
# ----------------------------------------------------------------------------

ENDPOINT_STABILITY = "https://api.stability.ai/v2beta/stable-image/edit/inpaint"


def gerar_stability(imagem_png: bytes, mascara_png: bytes, prompt: str,
                    n: int = 4, crescer_mascara: int = 5,
                    prompt_negativo: str = "", **_) -> List[bytes]:
    """
    A Stability devolve UMA imagem por chamada, então fazemos n chamadas com
    sementes diferentes. É a API que mais respeita a máscara das três.
    """
    cabecalhos = {
        "authorization": f"Bearer {_chave('STABILITY_API_KEY')}",
        "accept": "image/*",
    }
    resultados: List[bytes] = []

    for indice in range(n):
        semente = random.randint(1, 2_000_000_000)
        print(f"    variação {indice + 1}/{n} (semente {semente})")
        arquivos = {
            "image": ("imagem.png", imagem_png, "image/png"),
            "mask": ("mascara.png", mascara_png, "image/png"),
        }
        campos = {
            "prompt": prompt,
            "output_format": "png",
            "grow_mask": str(max(0, min(20, crescer_mascara))),
            "seed": str(semente),
        }
        if prompt_negativo:
            campos["negative_prompt"] = prompt_negativo

        try:
            resposta = _com_retentativa(lambda: requests.post(
                ENDPOINT_STABILITY, headers=cabecalhos, files=arquivos,
                data=campos, timeout=TEMPO_LIMITE))
        except ErroProvedor as erro:
            # Cada chamada é cobrada. Se já temos imagens pagas, NUNCA as
            # descartamos por causa de uma falha posterior (ex.: crédito
            # acabou no meio): devolvemos o que chegou e avisamos.
            if resultados:
                print(f"    aviso: variação {indice + 1} falhou ({erro}). "
                      f"Seguindo com as {len(resultados)} já geradas.")
                break
            raise
        resultados.append(resposta.content)

    return resultados


# ----------------------------------------------------------------------------
# Google Gemini — generateContent com saída de imagem
# ----------------------------------------------------------------------------

ENDPOINT_GEMINI = ("https://generativelanguage.googleapis.com/v1beta/"
                   "models/{modelo}:generateContent")


def gerar_gemini(imagem_png: bytes, mascara_png: bytes, prompt: str,
                 n: int = 4, modelo: str = "gemini-2.5-flash-image", **_) -> List[bytes]:
    """
    O Gemini NÃO tem parâmetro de máscara. Mandamos a máscara como segunda
    imagem de referência e explicamos no texto o que ela significa.

    Isso é mais frágil que inpainting de verdade — mas, como a fidelidade é
    garantida depois na composição, o pior cenário é a variação ser
    descartável, nunca o arquivo final ficar adulterado fora da máscara.
    """
    chave = _chave("GEMINI_API_KEY")
    url = ENDPOINT_GEMINI.format(modelo=modelo)
    cabecalhos = {"x-goog-api-key": chave, "Content-Type": "application/json"}

    instrucao = (
        f"{prompt}\n\n"
        "A segunda imagem é um mapa de região: a área BRANCA é a única parte "
        "que pode ser repintada. Mantenha tudo que está na área PRETA "
        "exatamente como está — mesmo rosto, mesma pele, mesmo cabelo, mesmas "
        "mãos, mesma calça, mesmo fundo, mesma luz e mesmo enquadramento. "
        "Devolva a imagem inteira, na mesma resolução e composição."
    )

    corpo = {
        "contents": [{
            "parts": [
                {"inline_data": {"mime_type": "image/png",
                                 "data": base64.b64encode(imagem_png).decode()}},
                {"inline_data": {"mime_type": "image/png",
                                 "data": base64.b64encode(mascara_png).decode()}},
                {"text": instrucao},
            ]
        }],
        "generationConfig": {"responseModalities": ["IMAGE"]},
    }

    resultados: List[bytes] = []
    for indice in range(n):
        print(f"    variação {indice + 1}/{n}")
        try:
            resposta = _com_retentativa(lambda: requests.post(
                url, headers=cabecalhos, json=corpo, timeout=TEMPO_LIMITE))
        except ErroProvedor as erro:
            if resultados:  # mesma regra: imagem paga não se descarta
                print(f"    aviso: variação {indice + 1} falhou ({erro}). "
                      f"Seguindo com as {len(resultados)} já geradas.")
                break
            raise
        dados = resposta.json()
        imagem = _extrair_imagem_gemini(dados)
        if imagem is None:
            print(f"    aviso: variação {indice + 1} não trouxe imagem; pulando")
            continue
        resultados.append(imagem)

    if not resultados:
        raise ErroProvedor("O Gemini não devolveu nenhuma imagem.")
    return resultados


def _extrair_imagem_gemini(dados: dict) -> Optional[bytes]:
    for candidato in dados.get("candidates", []):
        for parte in candidato.get("content", {}).get("parts", []):
            embutido = parte.get("inlineData") or parte.get("inline_data")
            if embutido and embutido.get("data"):
                return base64.b64decode(embutido["data"])
    return None


# ----------------------------------------------------------------------------
# Registro: é isto que --provedor seleciona
# ----------------------------------------------------------------------------

PROVEDORES = {
    "openai": {
        "funcao": gerar_openai,
        "mascara": "openai",       # RGBA, alfa transparente = editar
        "variavel": "OPENAI_API_KEY",
        "lado_maximo": 1536,
        "tamanhos": ["1024x1024", "1024x1536", "1536x1024"],
    },
    "stability": {
        "funcao": gerar_stability,
        "mascara": "stability",    # tons de cinza, branco = editar
        "variavel": "STABILITY_API_KEY",
        "lado_maximo": 1536,
        "tamanhos": None,          # aceita a proporção que enviarmos
    },
    "gemini": {
        "funcao": gerar_gemini,
        "mascara": "stability",    # usa o mesmo mapa em tons de cinza
        "variavel": "GEMINI_API_KEY",
        "lado_maximo": 1536,
        "tamanhos": None,
    },
}
