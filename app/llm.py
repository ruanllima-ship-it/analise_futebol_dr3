import os
import time

import groq
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from app.estatisticas import (PERIODOS, _normalizar, estatisticas_times, eventos_principais, perfil_jogador, placar,
                               tabela_jogadores)

load_dotenv()

MODELO = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

ESTILOS = {
    "formal": {
        "descricao": "formal, objetivo e com linguagem de jornal, frases diretas, sem girias e sem exageros",
        "exemplo": "Aos 30 minutos, o atacante aproveitou a assistencia do meia e abriu o placar.",
        "estatisticas": False,
        "temperatura": 0.3,
    },
    "humoristico": {
        "descricao": "humoristico, descontraido e criativo, com comparacoes engracadas do dia a dia, girias de futebol e bordoes "
                     "de narrador em quase todo paragrafo, mas sem ofender jogadores, torcidas ou paises",
        "exemplo": "O goleiro pulou com tanta vontade que quase pegou um voo, mas a bola ja estava la no fundo da rede, "
                   "tranquila igual aposentado na praca.",
        "estatisticas": False,
        "temperatura": 0.7,
    },
    "tecnico": {
        "descricao": "tecnico, como um analista tatico: explique o efeito das substituicoes e use os numeros da ficha "
                     "(finalizacoes, finalizacoes no alvo, xG, precisao de passes, desarmes) para mostrar o que cada time fez",
        "exemplo": "Com 60% dos passes, a equipe controlou a posse, mas so transformou essa vantagem em perigo real "
                   "em 4 finalizacoes no alvo.",
        "estatisticas": True,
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
- Nao calcule intervalos entre lances (como "tres minutos depois"); cite o minuto que esta na ficha.
- Cada jogador pertence ao time indicado na ficha. Confira o time antes de citar um cartao ou substituicao.
- As estatisticas "DO JOGO INTEIRO" valem para a partida toda; para falar de um tempo especifico,
  use somente as "ESTATISTICAS POR TEMPO".
- Na disputa de penaltis, siga a ordem das cobrancas e copie o placar parcial que esta entre parenteses
  em cada cobranca. Quem errou nao muda o placar.
- Antes de responder, confira cada placar, minuto, nome e time do seu texto contra a ficha.
- Escreva em portugues do Brasil, com acentuacao correta, usando os nomes dos times como estao na ficha
  (com artigo correto: a Argentina, a França)."""

PROMPT_RESUMO = ChatPromptTemplate.from_messages([
    ("system", "Voce e um jornalista esportivo que escreve resumos curtos de partidas de futebol.\n\n" + REGRAS + """
- Comece pelo resultado final. Se o jogo terminou empatado e foi decidido nos penaltis, diga que os times empataram
  e que o vencedor ganhou nos penaltis (nunca escreva "venceu por 3 a 3").
- Depois cite os autores dos gols, os minutos e as assistencias, e por ultimo os cartoes de forma breve.
- No resumo, nao fale da parte do corpo nem da tecnica dos chutes.
- No maximo 2 paragrafos e 130 palavras, texto corrido, sem listas e sem titulo.

Exemplos do tom esperado (dados ficticios):
"O time A venceu o time B por 3 a 1. Os destaques foram os gols de Joao e Lucas, alem de uma assistencia de Ana."
"O time C e o time D empataram em 2 a 2 apos a prorrogacao, e o time C venceu nos penaltis por 5 a 4."
"""),
    ("human", "Ficha da partida:\n{fatos}"),
])

PROMPT_NARRACAO = ChatPromptTemplate.from_messages([
    ("system", "Voce e um narrador de futebol. Conte a partida em ordem cronologica.\n\n" + REGRAS + """
- Estilo pedido: {estilo}.
- Exemplo de frase nesse estilo (ficticia, so para mostrar o tom): "{exemplo}"
- O estilo muda so o jeito de contar. Os fatos tem que continuar exatamente iguais aos da ficha.
- Passe por todos os gols, pelos cartoes, pelas substituicoes que mudaram o jogo e pela disputa de penaltis, se houver.
- {uso_estatisticas}
- Divida em paragrafos curtos por fase do jogo (1o tempo, 2o tempo, prorrogacao, penaltis).
- Texto corrido: sem listas, sem marcadores, sem emojis e sem titulo.
- Entre {minimo} e {maximo} palavras."""),
    ("human", "Ficha da partida:\n{fatos}"),
])


PROMPT_JOGADOR = ChatPromptTemplate.from_messages([
    ("system", """Voce e um analista de desempenho de futebol. Escreva uma analise curta da atuacao de um jogador.
- Use SOMENTE os numeros do perfil e o contexto da partida. Nao invente lances.
- Compare com os destaques da partida quando ajudar (ex.: se ele foi o que mais deu passes).
- Leve em conta os minutos jogados: um reserva com poucos minutos nao deve ser cobrado como um titular.
- Escreva em portugues do Brasil, de 3 a 5 frases, texto corrido, sem listas e sem titulo."""),
    ("human", "Perfil do jogador:\n{perfil}\n\nContexto da partida:\n{contexto}"),
])


PROMPT_REVISAO = ChatPromptTemplate.from_messages([
    ("system", """Voce e um revisor de fatos de textos sobre futebol. Compare o texto com a ficha da partida.
Corrija SOMENTE erros de fato:
- placar (final, parcial depois de cada gol e parcial em cada cobranca de penalti);
- minutos, nomes, times de cada jogador, totais e porcentagens;
- expressoes de tempo entre lances ("tres minutos depois"): troque pelo minuto da ficha;
- palavras que contradizem o placar ("virou" quando so empatou, "venceu por 3 a 3", "manteve a vantagem" num empate);
- porcentagem de posse tratada como acerto de passe, ou o contrario;
- numero do jogo inteiro (ex.: total de desarmes) apresentado como se fosse de um tempo so;
- disputa de penaltis resumida de forma vaga ou errada: reescreva citando cada cobranca na ordem da ficha;
- fatos que nao estao na ficha: apague.
Mantenha o estilo, o tom, as piadas, a ordem e o tamanho do texto. Nao acrescente informacoes novas.
Nao use negrito, markdown ou marcacoes para mostrar o que mudou.
Responda apenas com o texto final completo e corrigido, sem comentarios."""),
    ("human", "Ficha da partida:\n{fatos}\n\nTexto para revisar:\n{texto}"),
])


class ErroLLM(Exception):
    pass


def criar_modelo(temperatura: float = 0.3, esforco: str = "low") -> ChatGroq:
    if not os.getenv("GROQ_API_KEY"):
        raise ErroLLM("GROQ_API_KEY nao encontrada. Crie o arquivo .env a partir do .env.example")
    return ChatGroq(model=MODELO, temperature=temperatura, reasoning_effort=esforco, max_tokens=3500, timeout=90, max_retries=2)


def _pais(nome: str) -> str:
    return PAISES.get(nome, nome)


def fatos_da_partida(match_id: int) -> dict:
    jogadores = tabela_jogadores(match_id)
    destaques = {}
    for coluna in ("gols", "assistencias", "finalizacoes", "passes", "desarmes", "dribles_certos"):
        top = jogadores.sort_values(coluna, ascending=False).head(3)
        destaques[coluna] = [{"jogador": j, "time": t, coluna: int(v)} for j, t, v in zip(top["jogador"], top["time"], top[coluna]) if v > 0]
    placar_jogo = placar(match_id)
    return {
        "placar": placar_jogo,
        "eventos": eventos_principais(match_id),
        "estatisticas_dos_times": estatisticas_times(match_id),
        "estatisticas_por_tempo": {PERIODOS[p]: estatisticas_times(match_id, p) for p in PERIODOS
                                   if p <= (4 if placar_jogo["prorrogacao"] else 2)},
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

    linhas.append("\nCARTOES (tempo normal e prorrogacao, sem contar a disputa de penaltis):")
    for time in (p["time_casa"], p["time_fora"]):
        cartoes = [f"{e['jogador']} ({e['minuto_texto']})" for e in fatos["eventos"] if e["time"] == time and "Cartao" in e["tipo"]]
        linhas.append(f"{_pais(time)}: {len(cartoes)} - " + (", ".join(cartoes) if cartoes else "nenhum"))

    linhas.append("\nESTATISTICAS DOS TIMES NO JOGO INTEIRO (tempo normal + prorrogacao):")
    for time, est in fatos["estatisticas_dos_times"].items():
        linhas.append(f"{_pais(time)}: {est['finalizacoes']} finalizacoes ({est['finalizacoes_no_alvo']} no alvo), xG {est['xg']}, "
                      f"{est['passes']} passes ({est['precisao_passes']}% certos, posse de bola aproximada de {est['participacao_nos_passes']}%), "
                      f"{est['desarmes']} desarmes, {est['faltas']} faltas, {est['escanteios']} escanteios")

    linhas.append("\nESTATISTICAS POR TEMPO:")
    for periodo, por_time in fatos["estatisticas_por_tempo"].items():
        partes = [f"{_pais(t)} {e['finalizacoes']} finalizacoes ({e['finalizacoes_no_alvo']} no alvo, xG {e['xg']}), "
                  f"posse aproximada {e['participacao_nos_passes']}%" for t, e in por_time.items()]
        linhas.append(f"{periodo}: " + "; ".join(partes))

    linhas.append("\nDESTAQUES INDIVIDUAIS NO JOGO INTEIRO (top 3 de cada estatistica):")
    for coluna, lista in fatos["destaques_individuais"].items():
        if lista:
            linhas.append(f"{coluna}: " + ", ".join(f"{d['jogador']} ({_pais(d['time'])}) {d[coluna]}" for d in lista))
    return "\n".join(linhas)


def _executar(prompt: ChatPromptTemplate, variaveis: dict, temperatura: float, tentativas: int = 2) -> str:
    cadeia = prompt | criar_modelo(temperatura, "medium")
    texto = ""
    try:
        for _ in range(tentativas):
            resposta = cadeia.invoke(variaveis)
            cortada = resposta.response_metadata.get("finish_reason") == "length"
            texto = "" if cortada else (resposta.content or "").strip()
            if texto:
                break
    except groq.AuthenticationError as erro:
        raise ErroLLM("Chave da Groq invalida. Confira o GROQ_API_KEY no .env") from erro
    except groq.RateLimitError as erro:
        raise ErroLLM("Limite de uso da Groq atingido. Espere alguns segundos e tente de novo") from erro
    except groq.APIConnectionError as erro:
        raise ErroLLM("Nao foi possivel conectar na Groq (sem internet ou tempo esgotado)") from erro
    except groq.APIError as erro:
        raise ErroLLM(f"Erro da API da Groq: {erro}") from erro
    if not texto:
        raise ErroLLM("O modelo devolveu uma resposta vazia ou incompleta")
    texto = texto.replace("**", "")
    return texto[0].upper() + texto[1:]


def _revisar(ficha: str, texto: str) -> str:
    try:
        return _executar(PROMPT_REVISAO, {"fatos": ficha, "texto": texto}, 0.0)
    except ErroLLM as erro:
        print(f"Aviso: revisao nao concluida ({erro}). Usando o rascunho.")
        return texto


def resumir_partida(match_id: int, revisar: bool = True) -> dict:
    inicio = time.perf_counter()
    fatos = fatos_da_partida(match_id)
    ficha = ficha_da_partida(fatos)
    rascunho = _executar(PROMPT_RESUMO, {"fatos": ficha}, 0.3)
    texto = _revisar(ficha, rascunho) if revisar else rascunho
    return {"resumo": texto, "rascunho": rascunho, "fatos": fatos, "modelo": MODELO,
            "tempo_segundos": round(time.perf_counter() - inicio, 2)}


def narrar_partida(match_id: int, estilo: str, revisar: bool = True) -> dict:
    estilo = _normalizar(estilo)
    if estilo not in ESTILOS:
        raise ValueError(f"Estilo '{estilo}' invalido. Use: {', '.join(ESTILOS)}")
    inicio = time.perf_counter()
    fatos = fatos_da_partida(match_id)
    config = ESTILOS[estilo]
    if config["estatisticas"]:
        uso = "Use as estatisticas dos times e os destaques individuais ao longo da analise, explicando o que eles mostram."
    else:
        uso = "Nao faca paragrafo de estatisticas; no maximo cite um numero quando ele ajudar a contar a historia."
    ficha = ficha_da_partida(fatos)
    variaveis = {"fatos": ficha, "estilo": config["descricao"], "exemplo": config["exemplo"],
                 "uso_estatisticas": uso, "minimo": 250, "maximo": 400}
    rascunho = _executar(PROMPT_NARRACAO, variaveis, config["temperatura"])
    texto = _revisar(ficha, rascunho) if revisar else rascunho
    return {"estilo": estilo, "narracao": texto, "rascunho": rascunho, "modelo": MODELO, "tempo_segundos": round(time.perf_counter() - inicio, 2)}


def analisar_jogador(match_id: int, jogador: str, revisar: bool = True) -> dict:
    inicio = time.perf_counter()
    perfil = perfil_jogador(match_id, jogador)
    fatos = fatos_da_partida(match_id)
    texto_perfil = "\n".join(f"{chave}: {valor}" for chave, valor in perfil.items() if chave != "nome_completo")
    contexto = ficha_da_partida(fatos)
    rascunho = _executar(PROMPT_JOGADOR, {"perfil": texto_perfil, "contexto": contexto}, 0.3)
    analise = _revisar(f"PERFIL DO JOGADOR:\n{texto_perfil}\n\n{contexto}", rascunho) if revisar else rascunho
    return {"perfil": perfil, "analise": analise, "rascunho": rascunho, "modelo": MODELO, "tempo_segundos": round(time.perf_counter() - inicio, 2)}


if __name__ == "__main__":
    import sys

    estilo = sys.argv[1] if len(sys.argv) > 1 else "humoristico"
    resumo = resumir_partida(3869685)
    print("==== RESUMO (rascunho) ====")
    print(resumo["rascunho"])
    print("\n==== RESUMO (revisado) ====")
    print(resumo["resumo"])
    narracao = narrar_partida(3869685, estilo)
    print(f"\n==== NARRACAO {estilo.upper()} (rascunho) ====")
    print(narracao["rascunho"])
    print(f"\n==== NARRACAO {estilo.upper()} (revisada) ====")
    print(narracao["narracao"])
    print(f"\nTempo: resumo {resumo['tempo_segundos']} s | narracao {narracao['tempo_segundos']} s")
