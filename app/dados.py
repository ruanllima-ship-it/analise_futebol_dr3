import warnings
from functools import lru_cache

import pandas as pd
from requests.exceptions import HTTPError, RequestException
from statsbombpy import sb

warnings.filterwarnings("ignore")


class PartidaNaoEncontrada(Exception):
    pass


@lru_cache(maxsize=8)
def _baixar_eventos(match_id: int) -> pd.DataFrame:
    try:
        eventos = sb.events(match_id=match_id)
    except HTTPError as erro:
        raise PartidaNaoEncontrada(f"Partida {match_id} nao existe nos dados abertos da StatsBomb") from erro
    except RequestException as erro:
        raise ConnectionError(f"Falha ao acessar a StatsBomb: {erro}") from erro
    return eventos.sort_values("index").reset_index(drop=True)


@lru_cache(maxsize=8)
def _baixar_escalacoes(match_id: int) -> dict:
    try:
        return sb.lineups(match_id=match_id)
    except HTTPError as erro:
        raise PartidaNaoEncontrada(f"Escalacoes da partida {match_id} nao encontradas") from erro
    except RequestException as erro:
        raise ConnectionError(f"Falha ao acessar a StatsBomb: {erro}") from erro


def buscar_partida(match_id: int) -> pd.DataFrame:
    return _baixar_eventos(int(match_id)).copy()


def buscar_escalacoes(match_id: int) -> dict:
    return {time: tabela.copy() for time, tabela in _baixar_escalacoes(int(match_id)).items()}


if __name__ == "__main__":
    eventos = buscar_partida(3869685)
    print("Eventos:", eventos.shape[0], "| Colunas:", eventos.shape[1])
    print("Times:", ", ".join(eventos["team"].dropna().unique()))
    print(eventos[["minute", "team", "player", "type"]].head(10).to_string())
