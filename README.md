# Análise de Partidas de Futebol com LLM

Aplicação *data-driven* que analisa uma partida de futebol a partir dos dados abertos da **StatsBomb** (biblioteca `statsbombpy`) e usa um **LLM** (Groq, modelo `openai/gpt-oss-120b`) para gerar resumos, narrações e análises.

O projeto tem **duas versões independentes** com as mesmas funcionalidades:

| Versão | Tecnologias | Como usar |
|---|---|---|
| **API** | FastAPI + Pydantic + LangChain/Groq | rotas `/match_summary`, `/player_profile`, `/match_narration` (Swagger em `/docs`) |
| **Interface** | Streamlit + LangChain (agente ReAct com ferramentas) + Plotly | navegador, com filtros, gráficos, comparação e chat com o agente |

Partida usada nos exemplos: **final da Copa do Mundo de 2022, Argentina 3 x 3 França (4 x 2 nos pênaltis), `match_id` 3869685**. Qualquer outro ID dos dados abertos funciona (ex.: 3869519, 3869552, 3869684).

## Objetivo

Transformar os eventos brutos de uma partida (passes, finalizações, cartões, substituições etc.) em informação útil:

- **Perfil de jogador:** minutos, passes, precisão, finalizações, gols, assistências, desarmes, dribles, faltas e uma análise da atuação.
- **Sumarização:** texto curto com resultado, gols, assistências e cartões.
- **Narração personalizada:** a partida contada nos estilos **formal**, **humorístico** ou **técnico**.
- **Agente ReAct:** responde perguntas como "Quem deu mais passes na partida?" consultando os dados com ferramentas.

## Estrutura do projeto

```
analise_futebol_dr3/
├── app/                     # núcleo compartilhado pelas duas versões
│   ├── dados.py             # busca os dados brutos da partida na StatsBomb
│   ├── estatisticas.py      # placar, eventos principais, estatísticas e perfil de jogador
│   ├── llm.py               # prompts, chamadas ao Groq, revisão dos fatos e tratamento de erros
│   ├── ferramentas.py       # ferramentas (@tool) usadas pelo agente
│   └── agente.py            # agente ReAct (LangChain create_agent + memória)
├── api/                     # versão FastAPI
│   ├── modelos.py           # modelos Pydantic de entrada e saída
│   └── main.py              # rotas da API
├── streamlit_app.py         # versão Streamlit
├── requirements.txt
├── .env.example
└── README.md
```

## Como configurar

Pré-requisitos: Python 3.10 ou mais novo (testado no 3.14), Git e uma chave gratuita da Groq (https://console.groq.com/keys).

```bash
git clone https://github.com/ruanllima-ship-it/analise_futebol_dr3.git
cd analise_futebol_dr3
python -m venv venv
venv\Scripts\activate          # Windows (no Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

Copie o `.env.example` para `.env` e coloque a sua chave:

```
GROQ_API_KEY=sua_chave_aqui
```

Opcional: `GROQ_MODEL=openai/gpt-oss-20b` troca o modelo (o padrão é `openai/gpt-oss-120b`).

## Como executar

**API (FastAPI):**

```bash
uvicorn api.main:app --reload
```

Documentação interativa em http://127.0.0.1:8000/docs (Swagger) e http://127.0.0.1:8000/redoc.

**Interface (Streamlit):**

```bash
streamlit run streamlit_app.py
```

Abre em http://localhost:8501.

**Testes rápidos pelo terminal:**

```bash
py -m app.dados                  # dados brutos da partida
py -m app.estatisticas           # placar, gols e perfil do Messi
py -m app.llm humoristico        # resumo + narração (rascunho e revisada)
py -m app.agente                 # 5 perguntas ao agente
```

## Funcionalidades e exemplos

### Dados brutos (`app/dados.py`)

`buscar_partida(match_id)` recebe o ID e devolve o DataFrame de eventos da StatsBomb (4.407 eventos e 94 colunas na final de 2022). Um ID que não existe gera `PartidaNaoEncontrada`.

### API

| Método | Rota | Entrada | O que faz |
|---|---|---|---|
| GET | `/` | – | informações da API |
| POST | `/match_summary` | `match_id` | resumo com LLM + placar + eventos principais |
| POST | `/player_profile` | `match_id`, `jogador`, `incluir_analise` | estatísticas do jogador + análise com LLM |
| POST | `/match_narration` | `match_id`, `estilo` (`formal`, `humoristico`, `tecnico`) | narração no estilo escolhido |
| GET | `/players` | `match_id` | jogadores que entraram em campo |
| GET | `/match_events` | `match_id`, `tipo` (`gol`, `cartao`, `substituicao`) | eventos principais com filtro |

As entradas e saídas são validadas com **Pydantic**: `match_id` precisa ser maior que zero, `jogador` precisa ter de 2 a 60 caracteres e `estilo` só aceita os três valores acima. As respostas seguem os modelos `ResumoSaida`, `PerfilSaida` e `NarracaoSaida`.

#### `POST /match_summary`

Entrada:

```json
{ "match_id": 3869685 }
```

Saída (trecho):

```json
{
  "match_id": 3869685,
  "placar": {
    "time_casa": "Argentina", "time_fora": "France",
    "gols_casa": 3, "gols_fora": 3, "prorrogacao": true,
    "penaltis_casa": 4, "penaltis_fora": 2,
    "cobrancas": [{ "time": "France", "jogador": "Kylian Mbappé", "convertido": true }, "..."],
    "vencedor": "Argentina"
  },
  "eventos_principais": [
    { "minuto": 23, "minuto_texto": "23'", "periodo": "1o tempo", "time": "Argentina",
      "jogador": "Lionel Messi", "tipo": "Gol", "detalhe": "de penalti com o pe esquerdo",
      "assistencia": null, "placar": "Argentina 1 x 0 France" },
    "..."
  ],
  "resumo": "Argentina venceu a França nos pênaltis após empate em 3 a 3 na prorrogação. Os gols foram marcados por Lionel Messi aos 23' e 108', Ángel Di María aos 36' (assistência de Alexis MacAllister), Kylian Mbappé aos 80' e 81' (assistência de Marcus Thuram) e novamente aos 118'. A Argentina recebeu quatro cartões amarelos (Enzo Fernández, Marcos Acuña, Leandro Paredes e Gonzalo Montiel) e a França três (Adrien Rabiot, Marcus Thuram e Olivier Giroud).",
  "modelo": "openai/gpt-oss-120b",
  "tempo_segundos": 8.79
}
```

#### `POST /player_profile`

Entrada (aceita parte do nome):

```json
{ "match_id": 3869685, "jogador": "Messi", "incluir_analise": true }
```

Saída:

```json
{
  "match_id": 3869685,
  "perfil": {
    "jogador": "Lionel Messi", "nome_completo": "Lionel Andrés Messi Cuccittini",
    "time": "Argentina", "numero_camisa": 10, "posicao": "Right Wing", "titular": true,
    "minutos": 124, "passes": 60, "passes_certos": 49, "precisao_passes": 81.7,
    "assistencias": 0, "passes_para_finalizacao": 2, "finalizacoes": 5,
    "finalizacoes_no_alvo": 4, "gols": 2, "desarmes": 2, "interceptacoes": 0,
    "dribles_certos": 0, "faltas_cometidas": 2, "cartoes": []
  },
  "analise": "Lionel Messi atuou os 124 minutos como titular, marcando dois gols decisivos – um pênalti aos 23' e um meio-voleio aos 108' – e ainda converteu seu lance na disputa de pênaltis. Com 60 passes, 49 corretos e 81,7% de precisão, sua taxa de acerto ficou ligeiramente acima da média da equipe (80,8%), embora esteja bem atrás dos líderes de volume de passes. Ele disparou cinco finalizações, quatro delas no alvo [...]",
  "modelo": "openai/gpt-oss-120b",
  "tempo_segundos": 13.64
}
```

Com `"incluir_analise": false` a rota devolve só as estatísticas, sem chamar o LLM.

#### `POST /match_narration`

Entrada:

```json
{ "match_id": 3869685, "estilo": "humoristico" }
```

Saída (início da narração):

```json
{
  "match_id": 3869685,
  "estilo": "humoristico",
  "narracao": "No primeiro tempo a Argentina saiu com a bola nos pés como quem acha que a rede é um parque de diversões. Aos 23', Lionel Messi converteu de pênalti com o pé esquerdo e já deixava o placar 1 x 0 para a Argentina, como quem dá o primeiro gole num churrasco. Aos 36', Ángel Di María, ainda com o pé esquerdo e graças à assistência de Alexis MacAllister, ampliou para 2 x 0 [...]",
  "modelo": "openai/gpt-oss-120b",
  "tempo_segundos": 48.47
}
```

#### Erros

| Código | Quando acontece | Exemplo de `detail` |
|---|---|---|
| 400 | nome de jogador ambíguo | `Mais de um jogador encontrado para 'Martinez': Emiliano Martínez, Lautaro Martínez` |
| 404 | partida ou jogador não encontrado | `Jogador 'Neymar' nao participou desta partida` |
| 422 | entrada inválida (Pydantic) | `match_id` negativo ou `estilo` diferente de formal/humoristico/tecnico |
| 502 | falha no LLM | `Limite de uso da Groq atingido. Espere alguns segundos e tente de novo` |
| 503 | StatsBomb fora do ar ou sem internet | `Falha ao acessar a StatsBomb: ...` |

### Interface Streamlit

- **Barra lateral:** escolha da partida por ID (ou por uma lista de partidas de exemplo).
- **Topo:** placar, prorrogação, pênaltis e métricas dos dois times (finalizações, no alvo, xG, posse aproximada e acerto de passes).
- **Eventos:** filtros por tipo (gol, cartão, substituição), time e período; linha do tempo interativa e tabela.
- **Jogadores:** perfil do jogador com métricas e gráfico de barras, análise da atuação com LLM, ranking por estatística e período e tabela completa ordenável.
- **Comparação:** dois jogadores lado a lado em gráfico de barras agrupadas e tabela com a vantagem em cada estatística.
- **Resumo e narração:** geração do resumo e da narração nos três estilos, com opção de ver o rascunho antes da revisão.
- **Agente:** chat com o agente ReAct, perguntas de exemplo, botão de nova conversa e o raciocínio de cada resposta (Pensamento → Ação → Observação).

### Agente ReAct

Criado com `create_agent` do LangChain, memória `InMemorySaver` (lembra das perguntas anteriores da conversa). As ferramentas usam as mesmas funções que respondem às rotas da API, então o agente trabalha com os mesmos dados e regras da FastAPI sem depender do servidor da API ligado (as duas versões continuam independentes, como pede o enunciado). São 6 ferramentas:

| Ferramenta | Para que serve |
|---|---|
| `placar_da_partida` | placar, prorrogação, pênaltis e vencedor |
| `ranking_jogadores` | "quem mais/menos" em uma estatística, por período e por time, considerando empates |
| `perfil_do_jogador` | todas as estatísticas de um jogador |
| `comparar_jogadores` | dois jogadores lado a lado |
| `buscar_lances` | lances com minuto: gols, finalizações (com xG), cartões, substituições, desarmes, dribles, faltas, interceptações e pênaltis da disputa |
| `estatisticas_dos_times` | números coletivos por período |

Respostas reais do agente:

| Pergunta | Ferramenta usada | Resposta |
|---|---|---|
| Quem deu mais passes na partida? | `ranking_jogadores` | Enzo Fernandez (Argentina) deu 94 passes, o maior número da partida. |
| Qual jogador teve mais finalizações no primeiro tempo? | `ranking_jogadores` | Alexis MacAllister e Ángel Di María (Argentina) empataram com 2 finalizações cada. |
| E no segundo tempo, quem foi? | `ranking_jogadores` | No segundo tempo, o jogador com mais finalizações foi Kylian Mbappé (França), com 4 finalizações. |
| Compare Messi e Mbappé: quem foi melhor? | `comparar_jogadores` | Tabela com 11 estatísticas; Messi à frente em passes, precisão, finalizações no alvo e desarmes, Mbappé em gols, finalizações e dribles. |
| Quem ganhou a Copa de 2018? | nenhuma | Desculpe, eu só respondo perguntas sobre a partida Argentina 3 x 3 França (pênaltis 4 x 2). |

## Engenharia de prompt

Os textos do LLM passaram por cinco versões, sempre comparando a saída com os dados:

1. **v1:** JSON cru com todos os eventos. O modelo inventou lances (gol "de cabeça" e "de bola parada"), disse que Di María "virou" quando era 1 x 0, embaralhou os pênaltis e errou a contagem de cartões.
2. **v2:** **ficha da partida** em texto: linha do tempo com minuto oficial e acréscimos (45+7'), placar parcial depois de cada gol, parte do corpo e técnica do chute, pênaltis em ordem e cartões já contados. Os fatos inventados sumiram.
3. **v3:** um **exemplo de frase por estilo** (few-shot), regra para empate decidido nos pênaltis, proibição de listas e emojis e estatísticas só no estilo técnico.
4. **v4:** **estatísticas por tempo** na ficha (a França não finalizou no 1º tempo), regras para não calcular intervalos ("três minutos depois") e para conferir o time de cada jogador.
5. **v5:** etapa de **revisão**: uma segunda chamada com temperatura 0 compara o texto com a ficha e corrige só os fatos, mantendo o estilo. Ela corrigiu, por exemplo, "1 x 0 para a França" para "1 x 0 para a Argentina".

Outras escolhas: temperatura por estilo (formal 0,3, humorístico 0,7, técnico 0,2), `reasoning_effort="medium"` e os dados calculados em Python antes de chegar ao modelo, para que o LLM só escreva e não faça contas.

## Tratamento de erros

- Chave ausente ou inválida, limite de uso da Groq, falta de conexão e erro da API viram `ErroLLM` com mensagem clara (502 na API e aviso na interface).
- Resposta vazia ou cortada pelo limite de tokens: nova tentativa; se a revisão falhar, o rascunho é usado.
- Agente: limite de passos (`GraphRecursionError`), remoção de respostas duplicadas e reescrita da resposta quando o modelo mistura o raciocínio interno no texto.
- Ferramentas devolvem `Erro: ...` em texto (jogador inexistente, estatística inválida, time que não jogou), e o agente explica o problema ao usuário.

## Observações

- Os dados vêm do repositório aberto da StatsBomb no GitHub e são baixados na primeira consulta de cada partida (alguns segundos).
- No plano gratuito da Groq, o `openai/gpt-oss-120b` tem limite de 30 requisições e 8 mil tokens por minuto. A narração faz duas chamadas (texto + revisão) e leva de 45 a 65 segundos.
- "Posse aproximada" é a participação de cada time no total de passes, já que a StatsBomb não entrega a posse pronta.
- Os minutos jogados contam do início (ou da entrada) até a substituição, a expulsão ou o fim da prorrogação.

## Tecnologias

statsbombpy 1.22.0 · pandas 3.1.2 · FastAPI 0.165.2 · Pydantic 2.14.4 · Uvicorn 0.56.0 · LangChain 1.5.2 · langchain-groq 1.2.1 · Streamlit 1.68.0 · Plotly 7.2.0 · python-dotenv 1.2.4

Autor: Ruan Luiz Fernandes da Silva Lima
