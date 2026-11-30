#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
editar_roupa.py
===============
Troca de figurino por inpainting com IA, mantendo o resto da foto intacto.

A regra do projeto é simples e inegociável: fora da máscara, NADA muda.
Nem um bit. O script prova isso ao final, com um relatório auditável.

COMO A FIDELIDADE É GARANTIDA
-----------------------------
Nenhuma API de inpainting respeita máscara pixel a pixel — todas vazam para
fora em maior ou menor grau. Então não pedimos fidelidade a elas. O fluxo é:

   original (resolução cheia, 16 bits, ICC)
        |
        +-- recorta a região da máscara com contexto
        |      |
        |      +-- manda para a IA (que gera o que quiser, em 8 bits)
        |      |
        |      +-- volta para a resolução do recorte (Lanczos)
        |
        +-- RECOMPÕE:  fora da máscara = bytes originais
                       dentro          = resultado da IA
                       borda           = rampa suave contida (feather)
        |
        +-- grava TIFF/PNG sem perdas, com o ICC original
        |
        +-- gera o diff que prova que a área externa está idêntica

DOIS PASSES
-----------
  Passe 1  troca a polo por uma camiseta preta lisa de gola careca
  Passe 2  veste a jaqueta trucker de camurça marrom por cima

Rodar o passe 2 em cima do resultado do passe 1 é o que faz a jaqueta cair
sobre a camiseta certa, e não sobre a polo antiga.

EXEMPLOS
--------
  # 1) só gerar a máscara e conferir antes de gastar crédito de API
  python editar_roupa.py --foto retrato.tif --so-mascara

  # 2) passe 1 (quatro variações da camiseta)
  python editar_roupa.py --foto retrato.tif --mascara saida/mascara_roupa.png --passe 1

  # 3) passe 2 em cima da variação 2 que você escolheu
  python editar_roupa.py --foto retrato.tif --mascara saida/mascara_roupa.png \
      --passe 2 --base saida/passe1_camiseta/v2.tif
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

# Permite rodar o script de qualquer pasta (por exemplo, de dentro da pasta
# das suas fotos) sem precisar instalar nada nem mexer no PYTHONPATH.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import composicao
import mascara as mod_mascara
import provedores


# ----------------------------------------------------------------------------
# Prompts padrão (os dois passes da edição)
# ----------------------------------------------------------------------------

PROMPT_CAMISETA = (
    "plain black slim fit crew neck t-shirt, matte cotton, no texture, "
    "no pattern, photorealistic"
)

PROMPT_JAQUETA = (
    "open dark brown suede trucker jacket, premium fashion, natural drape, "
    "worn over plain black t-shirt, hands in pockets, soft window light from "
    "left, photorealistic, editorial"
)

# Usado só pela Stability, que aceita prompt negativo.
# "tattoo" está aqui por experiência real: quando a camiseta sai mais justa
# que a peça original, o modelo precisa inventar o que aparece entre braço e
# tronco — e costuma inventar um braço tatuado.
NEGATIVO_CAMISETA = ("polo collar, buttons, placket, stripes, heather texture, "
                     "pattern, logo, print, text, wrinkled graphic, tattoo, "
                     "tattoos, ink, body art, bare skin, outline, seam")
NEGATIVO_JAQUETA = ("closed jacket, zipper, leather shine, logo, print, text, "
                    "distorted hands, extra arms, changed face, tattoo, tattoos, "
                    "ink, body art, outline, seam")


# ----------------------------------------------------------------------------
# Recorte: enquadrar a máscara com contexto, na proporção que a API aceita
# ----------------------------------------------------------------------------

def calcular_recorte(caixa: Tuple[int, int, int, int], largura: int, altura: int,
                     contexto: float,
                     proporcao: Optional[float]) -> Tuple[int, int, int, int]:
    """
    Dá à IA um recorte com folga em volta da máscara.

    Por que recortar em vez de mandar a foto inteira: a API trabalha em até
    ~1536px. Mandando a foto toda de 6000px, o torso chega com ~400px de
    detalhe. Mandando só o torso, ele chega com os 1536px inteiros — muito
    mais resolução real na área que importa.

    O 'contexto' existe para a IA ainda ver ombros, cabeça e a luz da janela,
    senão a jaqueta cai errado.
    """
    x1, y1, x2, y2 = caixa
    largura_caixa, altura_caixa = x2 - x1, y2 - y1
    centro_x, centro_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0

    nova_largura = largura_caixa * (1.0 + 2.0 * contexto)
    nova_altura = altura_caixa * (1.0 + 2.0 * contexto)

    if proporcao:  # proporcao = largura / altura exigida pela API
        if nova_largura / nova_altura > proporcao:
            nova_altura = nova_largura / proporcao
        else:
            nova_largura = nova_altura * proporcao

    # Nunca estourar os limites da foto, mantendo a proporção.
    fator = min(1.0, largura / nova_largura, altura / nova_altura)
    nova_largura *= fator
    nova_altura *= fator

    # Reposiciona o centro para o recorte caber inteiro dentro da imagem.
    centro_x = min(max(centro_x, nova_largura / 2), largura - nova_largura / 2)
    centro_y = min(max(centro_y, nova_altura / 2), altura - nova_altura / 2)

    rx1 = int(round(centro_x - nova_largura / 2))
    ry1 = int(round(centro_y - nova_altura / 2))
    rx2 = int(round(rx1 + nova_largura))
    ry2 = int(round(ry1 + nova_altura))

    rx1, ry1 = max(0, rx1), max(0, ry1)
    rx2, ry2 = min(largura, rx2), min(altura, ry2)
    return rx1, ry1, rx2, ry2


def escolher_tamanho_api(largura: int, altura: int,
                         tamanhos: Optional[List[str]],
                         lado_maximo: int) -> Tuple[int, int, Optional[str]]:
    """
    Decide em que resolução mandar o recorte.

    Se a API só aceita tamanhos fixos (caso da OpenAI), escolhemos o de
    proporção mais próxima. Senão, limitamos o lado maior e arredondamos
    para múltiplo de 64, que é o que os modelos de difusão preferem.
    """
    if tamanhos:
        desejada = largura / altura
        melhor = min(tamanhos,
                     key=lambda t: abs(int(t.split("x")[0]) / int(t.split("x")[1])
                                       - desejada))
        w, h = (int(v) for v in melhor.split("x"))
        return w, h, melhor

    fator = min(1.0, lado_maximo / max(largura, altura))
    w = max(64, int(round(largura * fator / 64)) * 64)
    h = max(64, int(round(altura * fator / 64)) * 64)
    return w, h, None


# ----------------------------------------------------------------------------
# Um passe completo
# ----------------------------------------------------------------------------

def executar_passe(original: composicao.ImagemFiel,
                   base: composicao.ImagemFiel,
                   mascara_passe: np.ndarray,
                   prompt: str,
                   prompt_negativo: str,
                   pasta: str,
                   args) -> List[str]:
    """
    Roda um passe inteiro: recorta, chama a API n vezes, recompõe cada
    variação contra a BASE e grava tudo com o relatório de fidelidade.

    'original' é sempre a foto de origem — é contra ela que o diff é medido.
    'base' é a imagem sobre a qual este passe pinta (no passe 1 as duas são a
    mesma; no passe 2, a base é o resultado escolhido do passe 1).
    """
    os.makedirs(pasta, exist_ok=True)
    config = provedores.PROVEDORES[args.provedor]

    caixa_mascara = composicao.caixa_da_mascara(mascara_passe)
    if caixa_mascara is None:
        raise SystemExit("A máscara está vazia. Revise o recorte.")

    if args.imagem_inteira:
        recorte = (0, 0, base.largura, base.altura)
    else:
        proporcao = None
        if config["tamanhos"]:
            principal = config["tamanhos"][1] if len(config["tamanhos"]) > 1 \
                else config["tamanhos"][0]
            proporcao = (int(principal.split("x")[0]) / int(principal.split("x")[1]))
        recorte = calcular_recorte(caixa_mascara, base.largura, base.altura,
                                   args.contexto, proporcao)

    rx1, ry1, rx2, ry2 = recorte
    print(f"  recorte enviado: {rx2 - rx1}x{ry2 - ry1} px "
          f"(origem {rx1},{ry1})")

    pedaco_imagem = base.pixels[ry1:ry2, rx1:rx2]
    pedaco_mascara = mascara_passe[ry1:ry2, rx1:rx2]

    largura_api, altura_api, texto_tamanho = escolher_tamanho_api(
        rx2 - rx1, ry2 - ry1, config["tamanhos"], config["lado_maximo"])
    print(f"  resolução enviada à API: {largura_api}x{altura_api}")

    imagem_reduzida = cv2.resize(pedaco_imagem, (largura_api, altura_api),
                                 interpolation=cv2.INTER_AREA)
    mascara_reduzida = cv2.resize(pedaco_mascara, (largura_api, altura_api),
                                  interpolation=cv2.INTER_NEAREST)

    imagem_png = provedores.array_para_png(imagem_reduzida)
    if config["mascara"] == "openai":
        mascara_png = provedores.mascara_estilo_openai(mascara_reduzida,
                                                       imagem_reduzida)
    else:
        mascara_png = provedores.mascara_estilo_stability(mascara_reduzida)

    # Cada adaptador aceita **_ para os parâmetros que não usa, então
    # podemos mandar o mesmo dicionário para qualquer provedor.
    parametros = dict(
        imagem_png=imagem_png,
        mascara_png=mascara_png,
        prompt=prompt,
        n=args.variacoes,
        tamanho=texto_tamanho or "1024x1536",
        prompt_negativo=prompt_negativo,
        crescer_mascara=args.crescer_mascara,
    )
    if args.modelo:
        parametros["modelo"] = args.modelo

    print(f"  chamando {args.provedor} para {args.variacoes} variações...")
    inicio = time.time()
    resultados = config["funcao"](**parametros)
    print(f"  IA respondeu em {time.time() - inicio:.0f}s "
          f"({len(resultados)} imagens)")

    # Alfa com feather contido: a rampa fica DENTRO da máscara, nunca fora.
    alfa = composicao.alfa_com_feather(mascara_passe, args.feather)

    caminhos: List[str] = []
    for indice, bruto in enumerate(resultados, start=1):
        gerado_pequeno = provedores.png_para_array(bruto)

        # A API pode ter devolvido noutra resolução: volta ao tamanho do recorte.
        quadro = composicao.encaixar_recorte(base, gerado_pequeno, recorte)

        final = composicao.compor(base, quadro, alfa)
        if args.casar_grao:
            final = composicao.casar_granulacao(original, final, mascara_passe,
                                                args.forca_grao)

        nome = f"v{indice}{args.extensao}"
        caminho = os.path.join(pasta, nome)
        final.origem = caminho
        composicao.salvar(final, caminho, bits=args.bits)
        caminhos.append(caminho)

        # Prova: compara SEMPRE contra o original de entrada do script.
        # A máscara usada na prova é a união dos passes já aplicados.
        relatorio = composicao.relatorio_fidelidade(
            original, final, args.mascara_acumulada, pasta, prefixo=f"v{indice}")

        marca = "OK" if relatorio["aprovado"] else "FALHOU"
        print(f"    v{indice}: {nome}  [fidelidade {marca}] "
              f"fora da máscara: {relatorio['pixels_alterados_fora_da_mascara']} "
              f"pixels alterados | área editada: "
              f"{relatorio['area_editada_percentual']}%")

        if not relatorio["aprovado"]:
            raise SystemExit(
                "ERRO GRAVE: a composição alterou pixels fora da máscara. "
                "Isso não deveria ser possível — não use este arquivo e "
                "abra um relato com o JSON do diff."
            )

    return caminhos


# ----------------------------------------------------------------------------
# Programa principal
# ----------------------------------------------------------------------------

def principal() -> None:
    analisador = argparse.ArgumentParser(
        description="Troca de figurino por inpainting, preservando a foto original.",
        formatter_class=argparse.RawDescriptionHelpFormatter)

    # --- entrada / saída ------------------------------------------------------
    analisador.add_argument("--foto", required=True,
                            help="Foto original (TIFF 16 bits de preferência; "
                                 "PNG e JPEG também servem).")
    analisador.add_argument("--saida", default="saida",
                            help="Pasta de saída (padrão: saida).")
    analisador.add_argument("--extensao", default=".tif",
                            choices=[".tif", ".tiff", ".png"],
                            help="Formato de saída, sempre sem perdas.")
    analisador.add_argument("--bits", type=int, default=16, choices=[8, 16],
                            help="Profundidade de bits da saída (padrão: 16).")

    # --- máscara --------------------------------------------------------------
    analisador.add_argument("--mascara",
                            help="PNG de máscara já pronto (branco = editar). "
                                 "Se omitido, é gerado automaticamente.")
    analisador.add_argument("--modo-mascara", default="mediapipe",
                            choices=["mediapipe", "sam"],
                            help="Como segmentar a roupa.")
    analisador.add_argument("--so-mascara", action="store_true",
                            help="Gera a máscara e a prévia e para. Use isso "
                                 "primeiro, ajuste à mão, e só então gere.")
    analisador.add_argument("--margem-cintura", type=float, default=0.0,
                            help="Ajuste fino da linha de corte da calça, como "
                                 "fração da altura do torso. Negativo sobe, "
                                 "positivo desce. Ex.: -0.05 sobe 5%%.")
    analisador.add_argument("--absorver-gola", type=int, default=18,
                            help="Raio, em pixels da foto original, para a "
                                 "máscara absorver gola e punhos que a "
                                 "segmentação deixou de fora. 0 desliga.")
    analisador.add_argument("--sem-auto-barra", action="store_true",
                            help="Desliga a detecção automática da barra da "
                                 "peça de cima (que usa a quebra de cor entre "
                                 "a camisa e a calça) e corta direto no "
                                 "quadril detectado pela pose.")
    analisador.add_argument("--sam-checkpoint",
                            help="Caminho do checkpoint do SAM (modo sam).")
    analisador.add_argument("--sam-caixa",
                            help="Caixa do tronco para o SAM: x1,y1,x2,y2.")

    # --- geração --------------------------------------------------------------
    analisador.add_argument("--provedor", default="stability",
                            choices=list(provedores.PROVEDORES.keys()),
                            help="API de inpainting (padrão: stability, a que "
                                 "mais respeita máscara).")
    analisador.add_argument("--modelo",
                            help="Sobrescreve o modelo do provedor.")
    analisador.add_argument("--variacoes", type=int, default=4,
                            help="Variações por passe (padrão: 4).")
    analisador.add_argument("--passe", default="ambos",
                            choices=["1", "2", "ambos"],
                            help="1 = camiseta, 2 = jaqueta, ambos = os dois.")
    analisador.add_argument("--base",
                            help="Imagem de entrada do passe 2 (a variação do "
                                 "passe 1 que você escolheu).")
    analisador.add_argument("--escolha", type=int, default=1,
                            help="Com --passe ambos: qual variação do passe 1 "
                                 "alimenta o passe 2 (padrão: 1).")
    analisador.add_argument("--prompt1", default=PROMPT_CAMISETA)
    analisador.add_argument("--prompt2", default=PROMPT_JAQUETA)

    # --- controle fino --------------------------------------------------------
    analisador.add_argument("--contexto", type=float, default=0.25,
                            help="Folga em volta da máscara enviada à IA "
                                 "(padrão: 0.25 = 25%%).")
    analisador.add_argument("--imagem-inteira", action="store_true",
                            help="Manda o quadro inteiro em vez do recorte "
                                 "(mais contexto, menos resolução).")
    analisador.add_argument("--dilatar-jaqueta", type=int, default=14,
                            help="Pixels de expansão da máscara no passe 2, "
                                 "para caber o volume da jaqueta.")
    analisador.add_argument("--feather", type=int, default=3,
                            help="Raio da borda suave, em pixels. A rampa é "
                                 "construída para DENTRO da máscara.")
    analisador.add_argument("--crescer-mascara", type=int, default=0,
                            help="grow_mask da Stability (0 a 20).")
    analisador.add_argument("--casar-grao", action="store_true",
                            help="Reinjeta granulação casada com o original "
                                 "DENTRO da máscara, para a emenda sumir.")
    analisador.add_argument("--forca-grao", type=float, default=1.0,
                            help="Intensidade da granulação casada.")

    args = analisador.parse_args()

    # ------------------------------------------------------------------------
    print("\n=== Edição de figurino por IA — modo alta fidelidade ===\n")

    print(f"[1/5] Carregando {args.foto}")
    original = composicao.carregar(args.foto)
    print(f"  {original.largura}x{original.altura} px | {original.bits} bits | "
          f"ICC: {'sim (' + str(len(original.icc)) + ' bytes)' if original.icc else 'ausente'}")
    if not original.icc:
        print("  aviso: a foto não traz perfil ICC embutido. A cor é preservada "
              "numericamente, mas sem perfil o visualizador assume sRGB.")

    # --- máscara -------------------------------------------------------------
    print("\n[2/5] Máscara da roupa")
    os.makedirs(args.saida, exist_ok=True)
    caminho_mascara = os.path.join(args.saida, "mascara_roupa.png")

    if args.mascara:
        print(f"  usando máscara fornecida: {args.mascara}")
        mascara_base = mod_mascara.carregar_mascara(
            args.mascara, original.altura, original.largura)
    else:
        if args.modo_mascara == "sam":
            if not (args.sam_checkpoint and args.sam_caixa):
                raise SystemExit("O modo sam exige --sam-checkpoint e --sam-caixa.")
            caixa = tuple(int(v) for v in args.sam_caixa.split(","))
            resultado = mod_mascara.gerar_por_sam(original.pixels,
                                                  args.sam_checkpoint, caixa)
        else:
            resultado = mod_mascara.gerar_por_mediapipe(
                original.pixels, margem_cintura=args.margem_cintura,
                auto_barra=not args.sem_auto_barra,
                absorver_gola=args.absorver_gola)
            if resultado.linha_cintura:
                print(f"  linha da cintura detectada em y={resultado.linha_cintura} "
                      f"(a calça abaixo disso está protegida)")
        mascara_base = resultado.mascara
        mod_mascara.salvar_mascara(mascara_base, caminho_mascara)
        print(f"  máscara salva: {os.path.abspath(caminho_mascara)}")

    cobertura = 100.0 * (mascara_base > 0).sum() / mascara_base.size
    print(f"  cobertura: {cobertura:.2f}% do quadro")

    caminho_previa = os.path.join(args.saida, "mascara_previa.jpg")
    mod_mascara.gerar_previa(original.pixels, mascara_base, caminho_previa)
    print(f"  prévia visual: {os.path.abspath(caminho_previa)}")

    if args.so_mascara:
        print("\nPronto. Abra a prévia, ajuste a máscara se precisar "
              "(branco = editar, preto = preservar) e rode de novo com "
              f"--mascara {caminho_mascara}\n")
        return

    # --- checagem de chave antes de gastar tempo -----------------------------
    variavel = provedores.PROVEDORES[args.provedor]["variavel"]
    if not os.environ.get(variavel):
        raise SystemExit(
            f"\nA variável de ambiente {variavel} não está definida.\n"
            f"  export {variavel}='sua-chave'\n")

    # Máscara acumulada: é contra ela que a prova de fidelidade é medida,
    # porque o passe 2 edita uma área maior que o passe 1.
    mascara_jaqueta = composicao.dilatar(mascara_base, args.dilatar_jaqueta)
    passes_pedidos = ["1", "2"] if args.passe == "ambos" else [args.passe]
    args.mascara_acumulada = (mascara_jaqueta if "2" in passes_pedidos
                              else mascara_base)

    base_atual = original
    caminhos_passe1: List[str] = []

    # --- passe 1: camiseta ---------------------------------------------------
    if "1" in passes_pedidos:
        print("\n[3/5] Passe 1 — camiseta preta lisa, gola careca")
        pasta = os.path.join(args.saida, "passe1_camiseta")
        caminhos_passe1 = executar_passe(
            original, base_atual, mascara_base,
            args.prompt1, NEGATIVO_CAMISETA, pasta, args)

    # --- passe 2: jaqueta ----------------------------------------------------
    if "2" in passes_pedidos:
        print("\n[4/5] Passe 2 — jaqueta trucker de camurça marrom, aberta")

        if args.base:
            print(f"  base: {args.base}")
            base_atual = composicao.carregar(args.base)
        elif caminhos_passe1:
            indice = min(max(1, args.escolha), len(caminhos_passe1)) - 1
            print(f"  base: variação {indice + 1} do passe 1 "
                  f"({os.path.basename(caminhos_passe1[indice])})")
            base_atual = composicao.carregar(caminhos_passe1[indice])
        else:
            print("  aviso: sem --base e sem passe 1 nesta execução. "
                  "A jaqueta vai ser pintada sobre a POLO original.")

        base_atual.icc = original.icc  # o ICC vem sempre do original
        pasta = os.path.join(args.saida, "passe2_jaqueta")
        executar_passe(original, base_atual, mascara_jaqueta,
                       args.prompt2, NEGATIVO_JAQUETA, pasta, args)

    # --- fim -----------------------------------------------------------------
    print("\n[5/5] Concluído.")
    print(f"  Arquivos em: {os.path.abspath(args.saida)}")
    print("  Cada variação tem ao lado:")
    print("    vN_diff_fora_mascara.png  -> precisa estar 100% preto")
    print("    vN_diff_amplificado.png   -> mostra o que mudou (só a roupa)")
    print("    vN_diff_relatorio.json    -> números auditáveis\n")


if __name__ == "__main__":
    try:
        principal()
    except KeyboardInterrupt:
        print("\nInterrompido.")
        sys.exit(130)
