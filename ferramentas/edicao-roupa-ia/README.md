# Troca de figurino por IA, sem perder a foto original

Script de inpainting com máscara que troca a roupa de um retrato mantendo
**tudo o mais idêntico ao original, pixel por pixel**: rosto, pele, cabelo,
mãos, calça, fundo, cor, luz e granulação.

Dois passes:

| Passe | O que faz |
|-------|-----------|
| 1 | Troca a polo por camiseta preta lisa, slim, gola careca, algodão fosco |
| 2 | Veste por cima a jaqueta trucker de camurça marrom-escura, aberta |

---

## A ideia central

Nenhuma API de inpainting respeita máscara pixel a pixel. A `gpt-image`
trabalha a máscara em blocos de ~16×16 e às vezes regenera quase a imagem
toda; o Gemini nem tem parâmetro de máscara. Pedir fidelidade à API é
pedir o que ela não sabe entregar.

Então este script **não pede**. A IA gera livremente, e a fidelidade é
imposta depois, no nosso lado:

```
original (resolução cheia, 16 bits, ICC)
   │
   ├─ recorta a área da máscara com folga ─→ IA gera ─→ volta à resolução cheia
   │
   ├─ RECOMPÕE:  fora da máscara = bytes do original
   │             dentro          = resultado da IA
   │             borda           = rampa suave construída para DENTRO
   │
   ├─ grava TIFF/PNG sem perdas, com o ICC original
   └─ gera o diff que PROVA que a área externa não mudou
```

A rampa de borda (*feather*) é erodida antes de ser desfocada, e zerada à
força fora da máscara. Então `alfa = 0` em 100% dos pixels externos — a
fidelidade deixa de ser promessa e vira consequência matemática.

---

## 1. Instalar

```bash
pip install -r requirements.txt
```

No **Linux** o MediaPipe precisa de bibliotecas gráficas do sistema:

```bash
sudo apt-get install -y libegl1 libgles2 libgl1 libglib2.0-0
```

No macOS e Windows não precisa disso.

## 2. Configurar a chave da API

Escolha um provedor e exporte a chave correspondente:

```bash
export STABILITY_API_KEY='...'   # recomendado: é o que mais respeita máscara
export OPENAI_API_KEY='...'      # alternativa
export GEMINI_API_KEY='...'      # alternativa (sem máscara nativa)
```

## 3. Rodar — três passos

### Passo A — gerar a máscara e conferir antes de gastar crédito

```bash
python editar_roupa.py --foto retrato.tif --so-mascara
```

Gera em `saida/`:
- `mascara_roupa.png` — a máscara, editável
- `mascara_previa.jpg` — a máscara em vermelho sobre a foto

**Abra a prévia e confira.** Se precisar, edite `mascara_roupa.png` no
Photoshop, GIMP ou Affinity: **branco = editar, preto = preservar**. Salve
por cima.

### Passo B — passe 1, a camiseta

```bash
python editar_roupa.py --foto retrato.tif \
    --mascara saida/mascara_roupa.png --passe 1
```

Saem 4 variações em `saida/passe1_camiseta/`. Escolha a sua.

### Passo C — passe 2, a jaqueta sobre a escolhida

```bash
python editar_roupa.py --foto retrato.tif \
    --mascara saida/mascara_roupa.png \
    --passe 2 --base saida/passe1_camiseta/v2.tif
```

> Rodar o passe 2 **sobre o resultado do passe 1** é o que faz a jaqueta cair
> sobre a camiseta nova, e não sobre a polo antiga.

Para os dois passes de uma vez (ele usa a variação 1 do passe 1 como base):

```bash
python editar_roupa.py --foto retrato.tif --passe ambos
```

---

## Conferir a prova de fidelidade

Cada variação vem com três arquivos ao lado:

| Arquivo | O que é |
|---------|---------|
| `vN_fora_mascara.png` | diferença **fora** da máscara — tem que ser **preto puro** |
| `vN_amplificado.png` | tudo que mudou, com ganho — só a roupa deve acender |
| `vN_relatorio.json` | números auditáveis |

No JSON, o que importa:

```json
"pixels_alterados_fora_da_mascara": 0,
"diferenca_maxima_fora_da_mascara": 0,
"aprovado": true
```

Se `aprovado` fosse `false`, o script **aborta** e não entrega o arquivo.
Testado com uma IA falsa devolvendo ruído puro em dois passes encadeados:
0 pixels alterados fora da máscara.

---

## Flags que você mais vai usar

| Flag | Para quê |
|------|----------|
| `--provedor stability\|openai\|gemini` | qual API usar |
| `--variacoes 4` | quantas opções por passe |
| `--extensao .tif --bits 16` | saída TIFF 16 bits (padrão) |
| `--feather 3` | raio da borda suave, em pixels |
| `--dilatar-jaqueta 14` | folga da máscara no passe 2, para o volume da jaqueta |
| `--contexto 0.25` | quanto de folga em volta da máscara vai para a IA |
| `--casar-grao` | reinjeta granulação casada com o original **dentro** da máscara |
| `--margem-cintura 0.05` | desce (ou sobe, se negativo) o corte da calça |
| `--absorver-gola 18` | raio para a máscara capturar gola e punhos perdidos |

---

## Como a máscara é construída

1. **Segmentação** com o parsing multiclasse do MediaPipe, que separa
   fundo / cabelo / pele do corpo / pele do rosto / roupa / acessórios.
   Só a classe *roupa* entra; pele e cabelo são subtraídos explicitamente.
2. **Barra da peça de cima** detectada pela **quebra de cor**, não por uma
   linha reta — barra de camisa é torta, e cortar reto no quadril deixaria
   uma faixa da polo aparecendo sob a roupa nova. A distância é medida em
   CIE Lab com a luminância pesada de forma assimétrica: ficar mais escuro
   quase não conta (é a mesma peça, na sombra), ficar mais claro conta quase
   inteiro (é a calça). Isso evita abrir buraco na parte sombreada da roupa.
3. **Gola e punhos** que a segmentação perdeu são absorvidos por cor, com
   pele e cabelo como trava intransponível.
4. **Calça, mãos, pescoço e rosto** ficam de fora por construção.

---

## Limites honestos

- **16 bits:** fora da máscara, os 16 bits do original são preservados
  exatamente. Dentro, o conteúdo vem da API, que trabalha em 8 bits — ou
  seja, a área editada é dado de 8 bits dentro de um arquivo de 16 bits.
  Isso não tem como contornar enquanto as APIs não entregarem 16 bits.

- **Gola:** trocar polo por gola careca significa que a IA precisa pintar
  pescoço onde havia colarinho. Isso acontece **dentro** da máscara, como
  previsto. Confira a nuca na prévia: uma tira fina de colarinho atrás do
  pescoço costuma escapar da segmentação e pede retoque manual na máscara.

- **Granulação:** a IA devolve imagem limpa demais, e sem grão a roupa nova
  "flutua" sobre a foto. Use `--casar-grao` — ele mede o ruído do original
  numa faixa vizinha à máscara e reinjeta equivalente só dentro dela. Não é
  filtro estético, é casamento técnico de textura.

- **Endpoints:** nomes de modelo e parâmetros das APIs mudam rápido. Se uma
  chamada falhar, confira a documentação do provedor e ajuste em
  `provedores.py` — os adaptadores estão isolados justamente para isso.

---

## Arquivos

| Arquivo | Papel |
|---------|-------|
| `editar_roupa.py` | CLI e orquestração dos dois passes |
| `composicao.py` | **núcleo de fidelidade**: feather, composição, ICC, bits, diff |
| `mascara.py` | segmentação da roupa, barra por cor, absorção de gola |
| `provedores.py` | adaptadores de OpenAI, Stability e Gemini |
