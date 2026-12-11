from typing import Literal

from pydantic import BaseModel, Field

PARTIDA_EXEMPLO = 3869685


class PartidaEntrada(BaseModel):
    match_id: int = Field(gt=0, description="ID da partida nos dados abertos da StatsBomb", examples=[PARTIDA_EXEMPLO])


class PerfilEntrada(PartidaEntrada):
    jogador: str = Field(min_length=2, max_length=60, description="Nome ou parte do nome do jogador", examples=["Messi"])
    incluir_analise: bool = Field(default=True, description="Se verdadeiro, o LLM escreve uma analise da atuacao")


class NarracaoEntrada(PartidaEntrada):
    estilo: Literal["formal", "humoristico", "tecnico"] = Field(description="Estilo da narracao", examples=["humoristico"])


class Cobranca(BaseModel):
    time: str
    jogador: str
    convertido: bool


class Placar(BaseModel):
    time_casa: str
    time_fora: str
    gols_casa: int = Field(ge=0)
    gols_fora: int = Field(ge=0)
    prorrogacao: bool
    penaltis_casa: int | None = None
    penaltis_fora: int | None = None
    cobrancas: list[Cobranca] = []
    vencedor: str | None


class Evento(BaseModel):
    minuto: int = Field(ge=0)
    minuto_texto: str
    periodo: str
    time: str
    jogador: str
    tipo: str
    detalhe: str = ""
    assistencia: str | None = None
    placar: str | None = None


class ResumoSaida(BaseModel):
    match_id: int
    placar: Placar
    eventos_principais: list[Evento]
    resumo: str
    modelo: str
    tempo_segundos: float


class NarracaoSaida(BaseModel):
    match_id: int
    estilo: str
    narracao: str
    modelo: str
    tempo_segundos: float


class PerfilJogador(BaseModel):
    jogador: str
    nome_completo: str
    time: str
    numero_camisa: int | None = None
    posicao: str | None = None
    titular: bool | None = None
    minutos: int = Field(ge=0)
    passes: int = Field(ge=0)
    passes_certos: int = Field(ge=0)
    precisao_passes: float = Field(ge=0, le=100)
    assistencias: int = Field(ge=0)
    passes_para_finalizacao: int = Field(ge=0)
    finalizacoes: int = Field(ge=0)
    finalizacoes_no_alvo: int = Field(ge=0)
    gols: int = Field(ge=0)
    desarmes: int = Field(ge=0)
    interceptacoes: int = Field(ge=0)
    dribles_certos: int = Field(ge=0)
    faltas_cometidas: int = Field(ge=0)
    cartoes: list[str] = []


class PerfilSaida(BaseModel):
    match_id: int
    perfil: PerfilJogador
    analise: str | None = None
    modelo: str | None = None
    tempo_segundos: float


class JogadorResumo(BaseModel):
    jogador: str
    time: str
    minutos: int


class Erro(BaseModel):
    detail: str
