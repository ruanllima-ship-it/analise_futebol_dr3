import time

from fastapi import FastAPI, HTTPException, Query

from api.modelos import (PARTIDA_EXEMPLO, Erro, Evento, JogadorResumo, NarracaoEntrada, NarracaoSaida, PartidaEntrada,
                         PerfilEntrada, PerfilSaida, Placar, ResumoSaida)
from app.dados import PartidaNaoEncontrada
from app.estatisticas import JogadorAmbiguo, eventos_principais, perfil_jogador, placar, tabela_jogadores
from app.llm import MODELO, ErroLLM, analisar_jogador, narrar_partida, resumir_partida

DESCRICAO = """
API de analise de partidas de futebol com dados abertos da StatsBomb e LLM (Groq).

Partida usada nos exemplos: **final da Copa do Mundo de 2022, Argentina x Franca (`match_id` 3869685)**.

* **/match_summary**: resumo da partida escrito pelo LLM, com placar e eventos principais.
* **/player_profile**: estatisticas de um jogador e analise da atuacao.
* **/match_narration**: narracao da partida em estilo formal, humoristico ou tecnico.
* **/players** e **/match_events**: consultas de apoio, sem LLM.
"""

ERROS = {400: {"model": Erro, "description": "Nome de jogador ambiguo"},
         404: {"model": Erro, "description": "Partida ou jogador nao encontrado"},
         502: {"model": Erro, "description": "Falha na chamada ao LLM"},
         503: {"model": Erro, "description": "StatsBomb fora do ar ou sem internet"}}

app = FastAPI(title="Analise de Partidas de Futebol", description=DESCRICAO, version="1.0.0")


def _tratar_erro(erro: Exception):
    if isinstance(erro, JogadorAmbiguo):
        raise HTTPException(status_code=400, detail=str(erro))
    if isinstance(erro, PartidaNaoEncontrada):
        raise HTTPException(status_code=404, detail=str(erro))
    if isinstance(erro, ValueError):
        raise HTTPException(status_code=404, detail=str(erro))
    if isinstance(erro, ConnectionError):
        raise HTTPException(status_code=503, detail=str(erro))
    if isinstance(erro, ErroLLM):
        raise HTTPException(status_code=502, detail=str(erro))
    raise erro


def _placar(match_id: int) -> Placar:
    p = placar(match_id)
    penaltis = p["penaltis"] or {}
    return Placar(time_casa=p["time_casa"], time_fora=p["time_fora"], gols_casa=p["gols_casa"], gols_fora=p["gols_fora"],
                  prorrogacao=p["prorrogacao"], penaltis_casa=penaltis.get(p["time_casa"]),
                  penaltis_fora=penaltis.get(p["time_fora"]), cobrancas=penaltis.get("cobrancas", []), vencedor=p["vencedor"])


@app.get("/", tags=["Inicio"])
def inicio():
    return {"mensagem": "API de analise de partidas. Documentacao em /docs", "partida_exemplo": PARTIDA_EXEMPLO,
            "modelo_llm": MODELO}


@app.post("/match_summary", response_model=ResumoSaida, responses=ERROS, tags=["Partida"])
def match_summary(entrada: PartidaEntrada):
    """Gera o resumo da partida com o LLM e devolve tambem o placar e os eventos principais
    (gols, assistencias, cartoes e substituicoes)."""
    try:
        resultado = resumir_partida(entrada.match_id)
        return ResumoSaida(match_id=entrada.match_id, placar=_placar(entrada.match_id),
                           eventos_principais=resultado["fatos"]["eventos"], resumo=resultado["resumo"],
                           modelo=resultado["modelo"], tempo_segundos=resultado["tempo_segundos"])
    except Exception as erro:
        _tratar_erro(erro)


@app.post("/player_profile", response_model=PerfilSaida, responses=ERROS, tags=["Jogador"])
def player_profile(entrada: PerfilEntrada):
    """Perfil detalhado de um jogador da partida: minutos, passes, finalizacoes, desarmes e outras estatisticas.
    Aceita parte do nome (ex.: "Messi", "Mbappe"). Com `incluir_analise`, o LLM comenta a atuacao."""
    try:
        if entrada.incluir_analise:
            resultado = analisar_jogador(entrada.match_id, entrada.jogador)
            return PerfilSaida(match_id=entrada.match_id, **resultado)
        inicio = time.perf_counter()
        perfil = perfil_jogador(entrada.match_id, entrada.jogador)
        return PerfilSaida(match_id=entrada.match_id, perfil=perfil, tempo_segundos=round(time.perf_counter() - inicio, 2))
    except Exception as erro:
        _tratar_erro(erro)


@app.post("/match_narration", response_model=NarracaoSaida, responses=ERROS, tags=["Partida"])
def match_narration(entrada: NarracaoEntrada):
    """Narracao da partida no estilo escolhido: `formal` (objetivo), `humoristico` (descontraido) ou
    `tecnico` (analise com estatisticas)."""
    try:
        resultado = narrar_partida(entrada.match_id, entrada.estilo)
        return NarracaoSaida(match_id=entrada.match_id, **resultado)
    except Exception as erro:
        _tratar_erro(erro)


@app.get("/players", response_model=list[JogadorResumo], responses=ERROS, tags=["Consultas"])
def players(match_id: int = Query(PARTIDA_EXEMPLO, gt=0, description="ID da partida")):
    """Lista os jogadores que entraram em campo, com time e minutos jogados."""
    try:
        tabela = tabela_jogadores(match_id)
        return tabela[["jogador", "time", "minutos"]].to_dict(orient="records")
    except Exception as erro:
        _tratar_erro(erro)


@app.get("/match_events", response_model=list[Evento], responses=ERROS, tags=["Consultas"])
def match_events(match_id: int = Query(PARTIDA_EXEMPLO, gt=0, description="ID da partida"),
                 tipo: list[str] | None = Query(None, description="Filtro: gol, cartao, substituicao")):
    """Eventos principais da partida, com filtro opcional por tipo."""
    try:
        return eventos_principais(match_id, tipo)
    except Exception as erro:
        _tratar_erro(erro)
