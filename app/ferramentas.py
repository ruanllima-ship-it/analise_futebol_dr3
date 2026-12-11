import json

import pandas as pd
from langchain_core.tools import tool

from app.dados import buscar_partida
from app.estatisticas import (PERIODOS, _normalizar, apelidos, encontrar_jogador, estatisticas_times, eventos_principais,
                              minuto_oficial, perfil_jogador, placar, tabela_jogadores)
from app.llm import PAISES

ESTATISTICAS = ["passes", "passes_certos", "precisao_passes", "assistencias", "passes_para_finalizacao", "finalizacoes",
                "finalizacoes_no_alvo", "gols", "desarmes", "interceptacoes", "dribles_certos", "faltas_cometidas", "minutos"]
TIPOS_DE_LANCE = ["gol", "finalizacao", "cartao", "substituicao", "desarme", "drible", "falta", "interceptacao",
                  "passe_para_finalizacao", "penalti_disputa"]


RESULTADOS = {"Goal": "gol", "Saved": "defendida", "Off T": "para fora", "Blocked": "bloqueada", "Post": "na trave",
              "Wayward": "sem direcao", "Saved To Post": "defendida na trave", "Saved Off Target": "defendida",
              "Won": "ganhou", "Success In Play": "ganhou", "Success Out": "ganhou (bola saiu)", "Lost In Play": "perdeu",
              "Lost Out": "perdeu (bola saiu)", "Complete": "certo", "Incomplete": "errado", "Yellow Card": "cartao amarelo",
              "Red Card": "cartao vermelho", "Second Yellow": "segundo amarelo"}


def _json(dados) -> str:
    return json.dumps(dados, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v))


def _time_da_partida(match_id: int, nome: str) -> str | None:
    if not nome:
        return None
    alvo = _normalizar(nome)
    for time in placar(match_id)["time_casa"], placar(match_id)["time_fora"]:
        if alvo in (_normalizar(time), _normalizar(PAISES.get(time, time))):
            return time
    raise ValueError(f"O time '{nome}' nao jogou esta partida")


def _periodo_valido(periodo: int) -> int | None:
    if periodo in (None, 0):
        return None
    if periodo not in PERIODOS:
        raise ValueError("Periodo invalido. Use 0 (jogo todo), 1, 2, 3 ou 4")
    return periodo


def criar_ferramentas(match_id: int) -> list:

    @tool
    def placar_da_partida() -> str:
        """Placar final, se teve prorrogacao, resultado e ordem da disputa de penaltis e o vencedor da partida."""
        return _json(placar(match_id))

    @tool
    def ranking_jogadores(estatistica: str, periodo: int = 0, time: str = "", quantidade: int = 5) -> str:
        """Ranking dos jogadores por uma estatistica, do maior para o menor. Use para perguntas de "quem mais" ou
        "quem menos". estatistica: passes, passes_certos, precisao_passes, assistencias, passes_para_finalizacao,
        finalizacoes, finalizacoes_no_alvo, gols, desarmes, interceptacoes, dribles_certos, faltas_cometidas, minutos.
        periodo: 0 = jogo inteiro, 1 = primeiro tempo, 2 = segundo tempo, 3 e 4 = tempos da prorrogacao.
        time: nome do time para filtrar (opcional)."""
        try:
            if estatistica not in ESTATISTICAS:
                return f"Erro: estatistica '{estatistica}' nao existe. Opcoes: {', '.join(ESTATISTICAS)}"
            periodo = _periodo_valido(periodo)
            if periodo and estatistica == "minutos":
                return "Erro: minutos jogados so existem para o jogo inteiro (periodo 0)"
            tabela = tabela_jogadores(match_id, periodo)
            filtro_time = _time_da_partida(match_id, time)
            if filtro_time:
                tabela = tabela[tabela["time"] == filtro_time]
            tabela = tabela.sort_values(estatistica, ascending=False)
            tabela = tabela[tabela[estatistica] > 0]
            if tabela.empty:
                return _json({"estatistica": estatistica, "ranking": [], "aviso": "nenhum jogador registrou essa estatistica"})
            corte = tabela[estatistica].iloc[min(quantidade, len(tabela)) - 1]
            top = tabela[tabela[estatistica] >= corte]
            return _json({"estatistica": estatistica, "periodo": PERIODOS.get(periodo, "jogo inteiro"),
                          "ranking": top[["jogador", "time", estatistica]].to_dict(orient="records")})
        except ValueError as erro:
            return f"Erro: {erro}"

    @tool
    def perfil_do_jogador(jogador: str) -> str:
        """Todas as estatisticas de um jogador na partida (minutos, passes, finalizacoes, gols, desarmes, cartoes etc.).
        Aceita parte do nome, por exemplo 'Messi'."""
        try:
            return _json(perfil_jogador(match_id, jogador))
        except ValueError as erro:
            return f"Erro: {erro}"

    @tool
    def comparar_jogadores(jogador_a: str, jogador_b: str, periodo: int = 0) -> str:
        """Compara as estatisticas de dois jogadores lado a lado. periodo: 0 = jogo inteiro, 1 a 4 = um tempo especifico."""
        try:
            periodo = _periodo_valido(periodo)
            nomes = [encontrar_jogador(match_id, jogador_a), encontrar_jogador(match_id, jogador_b)]
            tabela = tabela_jogadores(match_id, periodo).set_index("nome_completo").loc[nomes]
            comparacao = {}
            for coluna in [c for c in ESTATISTICAS if c in tabela.columns]:
                a, b = tabela[coluna].iloc[0], tabela[coluna].iloc[1]
                comparacao[coluna] = {tabela["jogador"].iloc[0]: a, tabela["jogador"].iloc[1]: b,
                                      "vantagem": tabela["jogador"].iloc[0] if a > b else tabela["jogador"].iloc[1] if b > a else "empate"}
            return _json({"periodo": PERIODOS.get(periodo, "jogo inteiro"),
                          "times": dict(zip(tabela["jogador"], tabela["time"])), "comparacao": comparacao})
        except ValueError as erro:
            return f"Erro: {erro}"

    @tool
    def buscar_lances(tipo: str, jogador: str = "", time: str = "", periodo: int = 0) -> str:
        """Lista lances especificos da partida com minuto, jogador, time e resultado.
        tipo: gol, finalizacao, cartao, substituicao, desarme, drible, falta, interceptacao, passe_para_finalizacao,
        penalti_disputa. Filtros opcionais: jogador (parte do nome), time e periodo (0 = jogo inteiro, 1 a 4)."""
        try:
            tipo = _normalizar(tipo).replace(" ", "_")
            if tipo not in TIPOS_DE_LANCE:
                return f"Erro: tipo '{tipo}' nao existe. Opcoes: {', '.join(TIPOS_DE_LANCE)}"
            periodo = _periodo_valido(periodo)
            filtro_time = _time_da_partida(match_id, time)
            nome = encontrar_jogador(match_id, jogador) if jogador else None
            nomes = apelidos(match_id)

            if tipo in ("gol", "cartao", "substituicao"):
                lances = eventos_principais(match_id, [tipo])
                if periodo:
                    lances = [l for l in lances if l["periodo"] == PERIODOS[periodo]]
                if filtro_time:
                    lances = [l for l in lances if l["time"] == filtro_time]
                if nome:
                    lances = [l for l in lances if l["jogador"] == nomes.get(nome, nome)]
            else:
                eventos = buscar_partida(match_id)
                if tipo == "penalti_disputa":
                    eventos = eventos[(eventos["period"] == 5) & (eventos["type"] == "Shot")]
                else:
                    eventos = eventos[eventos["period"] <= 4]
                    if periodo:
                        eventos = eventos[eventos["period"] == periodo]
                    filtros = {
                        "finalizacao": eventos["type"] == "Shot",
                        "desarme": (eventos["type"] == "Duel") & (eventos.get("duel_type") == "Tackle"),
                        "drible": eventos["type"] == "Dribble",
                        "falta": eventos["type"] == "Foul Committed",
                        "interceptacao": eventos["type"] == "Interception",
                        "passe_para_finalizacao": (eventos["type"] == "Pass") & eventos.get("pass_shot_assist", pd.Series(False, index=eventos.index)).fillna(False).astype(bool),
                    }
                    eventos = eventos[filtros[tipo]]
                if filtro_time:
                    eventos = eventos[eventos["team"] == filtro_time]
                if nome:
                    eventos = eventos[eventos["player"] == nome]
                lances = []
                for ordem, (_, ev) in enumerate(eventos.iterrows(), start=1):
                    resultado = {"finalizacao": ev.get("shot_outcome"), "penalti_disputa": ev.get("shot_outcome"),
                                 "desarme": ev.get("duel_outcome"), "drible": ev.get("dribble_outcome"),
                                 "falta": ev.get("foul_committed_card"), "interceptacao": ev.get("interception_outcome"),
                                 "passe_para_finalizacao": "para " + str(nomes.get(ev.get("pass_recipient"), ev.get("pass_recipient")))}[tipo]
                    if tipo == "penalti_disputa":
                        lance = {"cobranca": ordem}
                    else:
                        lance = {"minuto": minuto_oficial(int(ev["minute"]), int(ev["period"])), "periodo": PERIODOS[ev["period"]]}
                    lance.update({"jogador": nomes.get(ev["player"], ev["player"]), "time": ev["team"],
                                  "resultado": None if pd.isna(resultado) else RESULTADOS.get(resultado, resultado)})
                    if tipo == "finalizacao":
                        lance["xg"] = round(float(ev.get("shot_statsbomb_xg", 0)), 2)
                    lances.append(lance)
            return _json({"tipo": tipo, "total": len(lances), "lances": lances[:30],
                          "aviso": "mostrando so os 30 primeiros" if len(lances) > 30 else ""})
        except ValueError as erro:
            return f"Erro: {erro}"

    @tool
    def estatisticas_dos_times(periodo: int = 0) -> str:
        """Estatisticas coletivas dos dois times: finalizacoes, no alvo, xG, passes, precisao, posse aproximada (participacao
        nos passes), escanteios, faltas e desarmes. periodo: 0 = jogo inteiro, 1 a 4 = um tempo especifico."""
        try:
            periodo = _periodo_valido(periodo)
            return _json({"periodo": PERIODOS.get(periodo, "jogo inteiro"), "times": estatisticas_times(match_id, periodo)})
        except ValueError as erro:
            return f"Erro: {erro}"

    return [placar_da_partida, ranking_jogadores, perfil_do_jogador, comparar_jogadores, buscar_lances, estatisticas_dos_times]
