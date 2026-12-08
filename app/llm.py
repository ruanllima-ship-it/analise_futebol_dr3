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
        "temperatura": 0.7,
    },
    "tecnico": {
        "descricao": "tecnico, como um analista tatico: use os numeros (finalizacoes, finalizacoes no alvo, xG, precisao de passes, "
                     "desarmes) para explicar o que cada time fez bem ou mal em cada fase do jogo",
        "temperatura": 0.2,
    },
}

PAISES = {"France": "França", "Germany": "Alemanha", "Spain": "Espanha", "England": "Inglaterra", "Brazil": "Brasil",
          "Netherlands": "Holanda", "Croatia": "Croácia", "Morocco": "Marrocos", "Belgium": "Bélgica", "Italy": "Itália",
          "Switzerland": "Suíça", "Japan": "Japão", "United States": "Estados Unidos", "Mexico": "México", "Poland": "Polônia"}

REGRAS = """Regras obrigatorias:
- Use SOMENTE os fatos da ficha. Nao invente lances, jogadas, nomes, minutos ou numeros.
- A ficha so diz a parte do corpo e a tecnica do gol quando elas aparecem. Nao diga que foi de cabeca, de falta,
  de bola parada ou de cruzamento se isso nao estiver escrito.
- Respeite o placar que aparece depois de cada gol: nao diga que um time virou o jogo se ele so ampliou ou empatou.
- Copie os totais (cartoes, finalizacoes, passes) exatamente como estao na ficha, sem recalcular.
- Na disputa de penaltis, siga a ordem das cobrancas e o time de cada cobrador.
- Escreva em portugues do Brasil, com acentuacao correta, usando os nomes dos times como estao na ficha
  (com artigo correto: a Argentina, a França)."""

PROMPT_RESUMO = ChatPromptTemplate.from_messages([
    ("system", "Voce e um jornalista esportivo que escreve resumos curtos de partidas de futebol.\n\n" + REGRAS + """
- Comece pelo resultado final (placar, se teve prorrogacao e o resultado dos penaltis, se houve).
- Depois cite os autores dos gols, os minutos e as assistencias, e por ultimo os cartoes de forma breve.
- No maximo 2 paragrafos e 130 palavras, texto corrido, sem listas e sem titulo.

Exemplo do tom esperado (dados ficticios):
"O time A venceu o time B por 3 a 1. Os destaques foram os gols de Joao e Lucas, alem de uma assistencia de Ana."
"""),
    ("human", "Ficha da partida:\n{fatos}"),
])

PROMPT_NARRACAO = ChatPromptTemplate.from_messages([
    ("system", "Voce e um narrador de futebol. Conte a partida em ordem cronologica.\n\n" + REGRAS + """
- Estilo pedido: {estilo}.
- O estilo muda so o jeito de contar. Os fatos tem que continuar exatamente iguais aos da ficha.
- Passe por todos os gols, pelos cartoes, pelas substituicoes que mudaram o jogo e pela disputa de penaltis, se houver.
- Divida em paragrafos curtos por fase do jogo (1o tempo, 2o tempo, prorrogacao, penaltis).
- Entre {minimo} e {maximo} palavras, sem titulo."""),
    ("human", "Ficha da partida:\n{fatos}"),
])


class ErroLLM(Exception):
    pass


def criar_modelo(temperatura: float = 0.3, esforco: str = "low") -> ChatGroq:
    if not os.getenv("GROQ_API_KEY"):
        raise ErroLLM("GROQ_API_KEY nao encontrada. Crie o arquivo .env a partir do .env.example")
    return ChatGroq(model=MODELO, temperature=temperatura, reasoning_effort=esforco, timeout=90, max_retries=2)


def _pais(nome: str) -> str:
    return PAISES.get(nome, nome)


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


def ficha_da_partida(fatos: dict) -> str:
    p = fatos["placar"]
    casa, fora = _pais(p["time_casa"]), _pais(p["time_fora"])
    linhas = [f"PARTIDA: {casa} x {fora}"]
    resultado = f"RESULTADO DO JOGO: {casa} {p['gols_casa']} x {p['gols_fora']} {fora}"
    if p["prorrogacao"]:
        resultado += " (apos prorrogacao)"
    linhas.append(resultado)
    if p["penaltis"]:
        linhas.append(f"PENALTIS: {casa} {p['penaltis'][p['time_casa']]} x {p['penaltis'][p['time_fora']]} {fora}")
    if p["vencedor"]:
        linhas.append(f"VENCEDOR: {_pais(p['vencedor'])}")

    linhas.append("\nLINHA DO TEMPO (minuto oficial, com acrescimos):")
    for e in fatos["eventos"]:
        texto = f"{e['minuto_texto']} ({e['periodo']}) {e['tipo'].upper()} - {_pais(e['time'])}: {e['jogador']}"
        if e["tipo"].startswith("Gol"):
            if e["detalhe"]:
                texto += f", {e['detalhe']}"
            texto += f", assistencia de {e['assistencia']}" if e["assistencia"] else ", sem assistencia"
            texto += f". Placar: {e['placar'].replace(p['time_casa'], casa).replace(p['time_fora'], fora)}"
        elif e["detalhe"]:
            texto += f" saiu, {e['detalhe']}"
        linhas.append(texto)

    if p["penaltis"]:
        linhas.append("\nDISPUTA DE PENALTIS (na ordem):")
        conta = {p["time_casa"]: 0, p["time_fora"]: 0}
        for i, c in enumerate(p["penaltis"]["cobrancas"], start=1):
            conta[c["time"]] += c["convertido"]
            situacao = "CONVERTEU" if c["convertido"] else "ERROU"
            linhas.append(f"{i}. {_pais(c['time'])} - {c['jogador']}: {situacao} "
                          f"({casa} {conta[p['time_casa']]} x {conta[p['time_fora']]} {fora})")

    linhas.append("\nCARTOES NO JOGO (sem contar a disputa de penaltis):")
    for time in (p["time_casa"], p["time_fora"]):
        cartoes = [f"{e['jogador']} ({e['minuto_texto']})" for e in fatos["eventos"] if e["time"] == time and "Cartao" in e["tipo"]]
        linhas.append(f"{_pais(time)}: {len(cartoes)} - " + (", ".join(cartoes) if cartoes else "nenhum"))

    linhas.append("\nESTATISTICAS DOS TIMES:")
    for time, est in fatos["estatisticas_dos_times"].items():
        linhas.append(f"{_pais(time)}: {est['finalizacoes']} finalizacoes ({est['finalizacoes_no_alvo']} no alvo), xG {est['xg']}, "
                      f"{est['passes']} passes ({est['precisao_passes']}% certos, {est['participacao_nos_passes']}% dos passes do jogo), "
                      f"{est['desarmes']} desarmes, {est['faltas']} faltas, {est['escanteios']} escanteios")

    linhas.append("\nDESTAQUES INDIVIDUAIS (top 3 de cada estatistica):")
    for coluna, lista in fatos["destaques_individuais"].items():
        if lista:
            linhas.append(f"{coluna}: " + ", ".join(f"{d['jogador']} ({_pais(d['time'])}) {d[coluna]}" for d in lista))
    return "\n".join(linhas)


def _executar(prompt: ChatPromptTemplate, variaveis: dict, temperatura: float) -> str:
    cadeia = prompt | criar_modelo(temperatura, "medium") | StrOutputParser()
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
    texto = _executar(PROMPT_RESUMO, {"fatos": ficha_da_partida(fatos)}, 0.3)
    return {"resumo": texto, "fatos": fatos, "modelo": MODELO, "tempo_segundos": round(time.perf_counter() - inicio, 2)}


def narrar_partida(match_id: int, estilo: str) -> dict:
    estilo = _normalizar(estilo)
    if estilo not in ESTILOS:
        raise ValueError(f"Estilo '{estilo}' invalido. Use: {', '.join(ESTILOS)}")
    inicio = time.perf_counter()
    fatos = fatos_da_partida(match_id)
    variaveis = {"fatos": ficha_da_partida(fatos), "estilo": ESTILOS[estilo]["descricao"],
                 "minimo": 250, "maximo": 400}
    texto = _executar(PROMPT_NARRACAO, variaveis, ESTILOS[estilo]["temperatura"])
    return {"estilo": estilo, "narracao": texto, "modelo": MODELO, "tempo_segundos": round(time.perf_counter() - inicio, 2)}


if __name__ == "__main__":
    print(ficha_da_partida(fatos_da_partida(3869685)))
    print("\n==== RESUMO ====")
    print(resumir_partida(3869685)["resumo"])
    print("\n==== NARRACAO HUMORISTICA ====")
    print()
    print(narrar_partida(3869685, "humoristico")["narracao"])
