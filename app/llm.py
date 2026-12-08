import json
import os
import time

import groq
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from app.estatisticas import _normalizar, estatisticas_times, eventos_principais, placar, tabela_jogadores

load_dotenv()

MODELO = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

ESTILOS = {
    "formal": {
        "descricao": "formal, tecnico e objetivo, linguagem de jornal, frases diretas, sem girias e sem exageros",
        "temperatura": 0.3,
    },
    "humoristico": {
        "descricao": "humoristico, descontraido e criativo, com comparacoes engracadas, girias de futebol e bordoes de narrador, "
                     "mas sem ofender jogadores, torcidas ou paises",
        "temperatura": 0.9,
    },
    "tecnico": {
        "descricao": "tecnico, como um analista tatico: use os numeros (finalizacoes, finalizacoes no alvo, xG, precisao de passes, "
                     "desarmes) para explicar o que cada time fez bem ou mal em cada fase do jogo",
        "temperatura": 0.2,
    },
}

REGRAS = """Regras:
- Use SOMENTE as informacoes do JSON. Nao invente lances, nomes, minutos ou numeros.
- Se uma informacao nao estiver nos dados, nao fale dela.
- Escreva em portugues do Brasil, com acentuacao correta.
- Escreva os nomes dos paises em portugues (France = Franca, Argentina = Argentina).
- Use os nomes dos jogadores como aparecem nos dados.
- Gols da disputa de penaltis nao entram no placar do jogo; informe a disputa separadamente."""

PROMPT_RESUMO = ChatPromptTemplate.from_messages([
    ("system", "Voce e um jornalista esportivo que escreve resumos curtos de partidas de futebol.\n\n" + REGRAS + """
- Comece pelo resultado final (placar, se teve prorrogacao e o resultado dos penaltis, se houve).
- Depois cite os autores dos gols e as assistencias e, por ultimo, os cartoes de forma breve.
- No maximo 2 paragrafos e 130 palavras, texto corrido, sem listas e sem titulo.

Exemplo do tom esperado (dados ficticios):
"O time A venceu o time B por 3 a 1. Os destaques foram os gols de Joao e Lucas, alem de uma assistencia de Ana."
"""),
    ("human", "Dados da partida em JSON:\n{fatos}"),
])

PROMPT_NARRACAO = ChatPromptTemplate.from_messages([
    ("system", "Voce e um narrador de futebol. Conte a partida em ordem cronologica.\n\n" + REGRAS + """
- Estilo pedido: {estilo}.
- Passe por todos os gols, pelos cartoes, pelas substituicoes que mudaram o jogo e pela disputa de penaltis, se houver.
- Divida em paragrafos curtos por fase do jogo (1o tempo, 2o tempo, prorrogacao, penaltis).
- Entre {minimo} e {maximo} palavras, sem titulo."""),
    ("human", "Dados da partida em JSON:\n{fatos}"),
])


class ErroLLM(Exception):
    pass


def criar_modelo(temperatura: float = 0.3) -> ChatGroq:
    if not os.getenv("GROQ_API_KEY"):
        raise ErroLLM("GROQ_API_KEY nao encontrada. Crie o arquivo .env a partir do .env.example")
    return ChatGroq(model=MODELO, temperature=temperatura, reasoning_effort="low", timeout=60, max_retries=2)


def fatos_da_partida(match_id: int) -> dict:
    jogadores = tabela_jogadores(match_id)
    destaques = {}
    for coluna in ("gols", "assistencias", "finalizacoes", "passes", "desarmes", "dribles_certos"):
        top = jogadores.sort_values(coluna, ascending=False).head(3)
        destaques[coluna] = [{"jogador": j, "time": t, coluna: int(v)} for j, t, v in zip(top["jogador"], top["time"], top[coluna]) if v > 0]
    return {
        "placar": placar(match_id),
        "eventos": eventos_principais(match_id),
        "estatisticas_dos_times": estatisticas_times(match_id),
        "destaques_individuais": destaques,
    }


def _executar(prompt: ChatPromptTemplate, variaveis: dict, temperatura: float) -> str:
    cadeia = prompt | criar_modelo(temperatura) | StrOutputParser()
    try:
        texto = cadeia.invoke(variaveis)
    except groq.AuthenticationError as erro:
        raise ErroLLM("Chave da Groq invalida. Confira o GROQ_API_KEY no .env") from erro
    except groq.RateLimitError as erro:
        raise ErroLLM("Limite de uso da Groq atingido. Espere alguns segundos e tente de novo") from erro
    except groq.APIConnectionError as erro:
        raise ErroLLM("Nao foi possivel conectar na Groq (sem internet ou tempo esgotado)") from erro
    except groq.APIError as erro:
        raise ErroLLM(f"Erro da API da Groq: {erro}") from erro
    if not texto or not texto.strip():
        raise ErroLLM("O modelo devolveu uma resposta vazia")
    return texto.strip()


def resumir_partida(match_id: int) -> dict:
    inicio = time.perf_counter()
    fatos = fatos_da_partida(match_id)
    texto = _executar(PROMPT_RESUMO, {"fatos": json.dumps(fatos, ensure_ascii=False)}, 0.3)
    return {"resumo": texto, "fatos": fatos, "modelo": MODELO, "tempo_segundos": round(time.perf_counter() - inicio, 2)}


def narrar_partida(match_id: int, estilo: str) -> dict:
    estilo = _normalizar(estilo)
    if estilo not in ESTILOS:
        raise ValueError(f"Estilo '{estilo}' invalido. Use: {', '.join(ESTILOS)}")
    inicio = time.perf_counter()
    fatos = fatos_da_partida(match_id)
    variaveis = {"fatos": json.dumps(fatos, ensure_ascii=False), "estilo": ESTILOS[estilo]["descricao"],
                 "minimo": 250, "maximo": 400}
    texto = _executar(PROMPT_NARRACAO, variaveis, ESTILOS[estilo]["temperatura"])
    return {"estilo": estilo, "narracao": texto, "modelo": MODELO, "tempo_segundos": round(time.perf_counter() - inicio, 2)}


if __name__ == "__main__":
    print(resumir_partida(3869685)["resumo"])
    print()
    print(narrar_partida(3869685, "humoristico")["narracao"])
