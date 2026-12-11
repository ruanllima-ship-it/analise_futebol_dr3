import unicodedata

import pandas as pd

from app.dados import buscar_escalacoes, buscar_partida

CARTOES = {"Yellow Card": "Cartao amarelo", "Second Yellow": "Segundo amarelo", "Red Card": "Cartao vermelho"}
NO_ALVO = {"Goal", "Saved", "Saved To Post"}
PERIODOS = {1: "1o tempo", 2: "2o tempo", 3: "1o tempo da prorrogacao", 4: "2o tempo da prorrogacao"}
FIM_DO_PERIODO = {1: 45, 2: 90, 3: 105, 4: 120}
PARTE_DO_CORPO = {"Left Foot": "pe esquerdo", "Right Foot": "pe direito", "Head": "cabeca", "Other": "outra parte do corpo"}
TECNICA = {"Volley": "de voleio", "Half Volley": "de meio voleio", "Lob": "por cobertura", "Overhead Kick": "de bicicleta",
           "Backheel": "de calcanhar", "Diving Header": "de peixinho"}


class JogadorAmbiguo(ValueError):
    pass


def _normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return texto.lower().strip()


def minuto_oficial(minuto: int, periodo: int) -> str:
    fim = FIM_DO_PERIODO.get(periodo)
    if fim and minuto >= fim:
        return f"{fim}+{minuto - fim + 1}'"
    return f"{minuto + 1}'"


def _instante(linha) -> float:
    return linha["minute"] + linha["second"] / 60


def _coluna(eventos: pd.DataFrame, nome: str) -> pd.Series:
    if nome in eventos.columns:
        return eventos[nome]
    return pd.Series(index=eventos.index, dtype=object)


def apelidos(match_id: int) -> dict:
    nomes = {}
    for tabela in buscar_escalacoes(match_id).values():
        for _, jogador in tabela.iterrows():
            apelido = jogador["player_nickname"]
            nomes[jogador["player_name"]] = apelido if isinstance(apelido, str) and apelido else jogador["player_name"]
    return nomes


def times(eventos: pd.DataFrame) -> list:
    return eventos.loc[eventos["type"] == "Starting XI", "team"].tolist()


def placar(match_id: int) -> dict:
    eventos = buscar_partida(match_id)
    casa, fora = times(eventos)
    jogo = eventos[eventos["period"] <= 4]
    gols = {casa: 0, fora: 0}
    for _, ev in jogo[(jogo["type"] == "Shot") & (_coluna(jogo, "shot_outcome") == "Goal")].iterrows():
        gols[ev["team"]] += 1
    for _, ev in jogo[jogo["type"] == "Own Goal For"].iterrows():
        gols[ev["team"]] += 1

    resultado = {"time_casa": casa, "time_fora": fora, "gols_casa": gols[casa], "gols_fora": gols[fora],
                 "prorrogacao": bool((eventos["period"] >= 3).any()), "penaltis": None}

    disputa = eventos[(eventos["period"] == 5) & (eventos["type"] == "Shot")]
    if not disputa.empty:
        nomes = apelidos(match_id)
        cobrancas = [{"time": ev["team"], "jogador": nomes.get(ev["player"], ev["player"]),
                      "convertido": ev["shot_outcome"] == "Goal"} for _, ev in disputa.iterrows()]
        resultado["penaltis"] = {
            casa: sum(c["convertido"] for c in cobrancas if c["time"] == casa),
            fora: sum(c["convertido"] for c in cobrancas if c["time"] == fora),
            "cobrancas": cobrancas,
        }

    if resultado["gols_casa"] != resultado["gols_fora"]:
        resultado["vencedor"] = casa if resultado["gols_casa"] > resultado["gols_fora"] else fora
    elif resultado["penaltis"]:
        p = resultado["penaltis"]
        resultado["vencedor"] = casa if p[casa] > p[fora] else fora
    else:
        resultado["vencedor"] = None
    return resultado


def eventos_principais(match_id: int, tipos: list | None = None) -> list:
    eventos = buscar_partida(match_id)
    nomes = apelidos(match_id)
    jogo = eventos[eventos["period"] <= 4]
    passes = eventos.set_index("id")
    casa, fora = times(eventos)
    gols = {casa: 0, fora: 0}
    lista = []

    for _, ev in jogo.iterrows():
        jogador = nomes.get(ev["player"], ev["player"])
        item = {"minuto": int(ev["minute"]) + 1, "minuto_texto": minuto_oficial(int(ev["minute"]), int(ev["period"])),
                "periodo": PERIODOS.get(ev["period"]), "time": ev["team"], "jogador": jogador}

        if ev["type"] == "Shot" and ev.get("shot_outcome") == "Goal":
            gols[ev["team"]] += 1
            partes = ["de penalti" if ev.get("shot_type") == "Penalty" else "", TECNICA.get(ev.get("shot_technique"), ""),
                      "com o " + PARTE_DO_CORPO[ev["shot_body_part"]] if ev.get("shot_body_part") in PARTE_DO_CORPO else ""]
            assistencia = None
            if pd.notna(ev.get("shot_key_pass_id")):
                autor = passes.loc[ev["shot_key_pass_id"], "player"]
                assistencia = nomes.get(autor, autor)
            lista.append({**item, "tipo": "Gol", "detalhe": " ".join(p for p in partes if p), "assistencia": assistencia,
                          "placar": f"{casa} {gols[casa]} x {gols[fora]} {fora}"})
        elif ev["type"] == "Own Goal For":
            gols[ev["team"]] += 1
            lista.append({**item, "tipo": "Gol contra", "detalhe": "a favor de " + ev["team"], "assistencia": None,
                          "placar": f"{casa} {gols[casa]} x {gols[fora]} {fora}"})
        elif ev["type"] in ("Foul Committed", "Bad Behaviour"):
            cartao = ev.get("foul_committed_card") if ev["type"] == "Foul Committed" else ev.get("bad_behaviour_card")
            if pd.notna(cartao):
                lista.append({**item, "tipo": CARTOES.get(cartao, cartao), "detalhe": "", "assistencia": None})
        elif ev["type"] == "Substitution":
            entrou = nomes.get(ev["substitution_replacement"], ev["substitution_replacement"])
            lista.append({**item, "tipo": "Substituicao", "detalhe": f"entrou {entrou}", "assistencia": None})

    if tipos:
        lista = [e for e in lista if _categoria(e["tipo"]) in {_normalizar(t) for t in tipos}]
    return lista


def _categoria(tipo: str) -> str:
    tipo = _normalizar(tipo)
    if tipo.startswith("gol"):
        return "gol"
    if "amarelo" in tipo or "vermelho" in tipo:
        return "cartao"
    return tipo


def _minutos_jogados(eventos: pd.DataFrame) -> dict:
    jogo = eventos[eventos["period"] <= 4]
    fim = _instante(jogo.iloc[-1])
    entrada, saida, time_do_jogador = {}, {}, {}

    for _, ev in jogo[jogo["type"] == "Starting XI"].iterrows():
        for jogador in ev["tactics"]["lineup"]:
            entrada[jogador["player"]["name"]] = 0.0
            time_do_jogador[jogador["player"]["name"]] = ev["team"]

    for _, ev in jogo[jogo["type"] == "Substitution"].iterrows():
        saida[ev["player"]] = _instante(ev)
        entrada[ev["substitution_replacement"]] = _instante(ev)
        time_do_jogador[ev["substitution_replacement"]] = ev["team"]

    expulsoes = jogo[_coluna(jogo, "foul_committed_card").isin(["Red Card", "Second Yellow"]) |
                     _coluna(jogo, "bad_behaviour_card").isin(["Red Card", "Second Yellow"])]
    for _, ev in expulsoes.iterrows():
        saida[ev["player"]] = _instante(ev)

    return {nome: (time_do_jogador[nome], round(saida.get(nome, fim) - inicio)) for nome, inicio in entrada.items()}


def tabela_jogadores(match_id: int, periodo: int | None = None) -> pd.DataFrame:
    eventos = buscar_partida(match_id)
    nomes = apelidos(match_id)
    minutos = _minutos_jogados(eventos)
    jogo = eventos[eventos["period"] <= 4]
    if periodo:
        jogo = jogo[jogo["period"] == periodo]

    linhas = []
    for nome, (time, mins) in minutos.items():
        ev = jogo[jogo["player"] == nome]
        passes = ev[ev["type"] == "Pass"]
        chutes = ev[ev["type"] == "Shot"]
        duelos = ev[ev["type"] == "Duel"]
        dribles = ev[ev["type"] == "Dribble"]
        faltas = ev[ev["type"] == "Foul Committed"]
        certos = int(passes["pass_outcome"].isna().sum())
        linhas.append({
            "jogador": nomes.get(nome, nome),
            "nome_completo": nome,
            "time": time,
            "minutos": mins,
            "passes": len(passes),
            "passes_certos": certos,
            "precisao_passes": round(100 * certos / len(passes), 1) if len(passes) else 0.0,
            "assistencias": int(_coluna(passes, "pass_goal_assist").fillna(False).astype(bool).sum()),
            "passes_para_finalizacao": int(_coluna(passes, "pass_shot_assist").fillna(False).astype(bool).sum()),
            "finalizacoes": len(chutes),
            "finalizacoes_no_alvo": int(chutes["shot_outcome"].isin(NO_ALVO).sum()) if len(chutes) else 0,
            "gols": int((chutes["shot_outcome"] == "Goal").sum()) if len(chutes) else 0,
            "desarmes": int((_coluna(duelos, "duel_type") == "Tackle").sum()),
            "interceptacoes": int((ev["type"] == "Interception").sum()),
            "dribles_certos": int((_coluna(dribles, "dribble_outcome") == "Complete").sum()),
            "faltas_cometidas": len(faltas),
        })
    tabela = pd.DataFrame(linhas)
    if periodo:
        tabela = tabela.drop(columns="minutos")
    return tabela.sort_values(["time", "jogador"]).reset_index(drop=True)


def encontrar_jogador(match_id: int, busca: str) -> str:
    tabela = tabela_jogadores(match_id)
    alvo = _normalizar(busca)
    for coluna in ("jogador", "nome_completo"):
        exato = tabela[tabela[coluna].map(_normalizar) == alvo]
        if len(exato) == 1:
            return exato.iloc[0]["nome_completo"]
    parecidos = tabela[tabela["jogador"].map(_normalizar).str.contains(alvo, regex=False) |
                       tabela["nome_completo"].map(_normalizar).str.contains(alvo, regex=False)]
    if len(parecidos) == 1:
        return parecidos.iloc[0]["nome_completo"]
    if len(parecidos) > 1:
        opcoes = ", ".join(parecidos["jogador"])
        raise JogadorAmbiguo(f"Mais de um jogador encontrado para '{busca}': {opcoes}")
    raise ValueError(f"Jogador '{busca}' nao participou desta partida")


def perfil_jogador(match_id: int, busca: str) -> dict:
    nome = encontrar_jogador(match_id, busca)
    tabela = tabela_jogadores(match_id)
    perfil = tabela[tabela["nome_completo"] == nome].iloc[0].to_dict()

    for tabela_time in buscar_escalacoes(match_id).values():
        linha = tabela_time[tabela_time["player_name"] == nome]
        if not linha.empty:
            linha = linha.iloc[0]
            perfil["numero_camisa"] = int(linha["jersey_number"])
            perfil["posicao"] = linha["positions"][0]["position"] if linha["positions"] else None
            perfil["titular"] = bool(linha["positions"]) and linha["positions"][0]["start_reason"] == "Starting XI"

    perfil["cartoes"] = [e["tipo"] for e in eventos_principais(match_id, ["cartao"]) if e["jogador"] == perfil["jogador"]]
    return {chave: valor.item() if hasattr(valor, "item") else valor for chave, valor in perfil.items()}


def estatisticas_times(match_id: int, periodo: int | None = None) -> dict:
    eventos = buscar_partida(match_id)
    jogo = eventos[eventos["period"] <= 4]
    if periodo:
        jogo = jogo[jogo["period"] == periodo]
    total_passes = (jogo["type"] == "Pass").sum()
    resultado = {}
    for time in times(eventos):
        ev = jogo[jogo["team"] == time]
        passes = ev[ev["type"] == "Pass"]
        chutes = ev[ev["type"] == "Shot"]
        resultado[time] = {
            "finalizacoes": len(chutes),
            "finalizacoes_no_alvo": int(chutes["shot_outcome"].isin(NO_ALVO).sum()) if len(chutes) else 0,
            "passes": len(passes),
            "precisao_passes": round(100 * passes["pass_outcome"].isna().mean(), 1) if len(passes) else 0.0,
            "participacao_nos_passes": round(100 * len(passes) / total_passes, 1) if total_passes else 0.0,
            "escanteios": int((_coluna(passes, "pass_type") == "Corner").sum()),
            "faltas": int((ev["type"] == "Foul Committed").sum()),
            "desarmes": int(((ev["type"] == "Duel") & (_coluna(ev, "duel_type") == "Tackle")).sum()),
            "xg": round(float(_coluna(chutes, "shot_statsbomb_xg").sum()), 2),
        }
    return resultado


if __name__ == "__main__":
    partida = 3869685
    print(placar(partida))
    print()
    for evento in eventos_principais(partida, ["gol"]):
        print(evento)
    print()
    print(perfil_jogador(partida, "Messi"))
