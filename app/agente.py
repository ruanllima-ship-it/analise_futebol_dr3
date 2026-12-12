import re
import time
import uuid

import groq
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from app.estatisticas import placar
from app.ferramentas import criar_ferramentas
from app.llm import PAISES, ErroLLM, criar_modelo

INSTRUCOES = """Voce e um analista de futebol que responde perguntas sobre UMA partida: {partida}.

Trabalhe no ciclo ReAct: pense no que precisa descobrir, chame a ferramenta adequada, leia o resultado e
so entao responda. Se a pergunta tiver varias partes, chame quantas ferramentas forem necessarias.

Como escolher a ferramenta:
- "quem mais / quem menos / maior / menor" -> ranking_jogadores
- comparar dois jogadores -> comparar_jogadores
- lances com minuto (gols, finalizacoes, cartoes, desarmes, penaltis) -> buscar_lances
- tudo sobre um jogador -> perfil_do_jogador
- numeros dos times (posse, xG, finalizacoes do time) -> estatisticas_dos_times
- placar, prorrogacao, penaltis e vencedor -> placar_da_partida

Periodos: primeiro tempo = 1, segundo tempo = 2, prorrogacao = 3 e 4 (consulte os dois), jogo inteiro = 0.

Regras:
- Todo numero, nome e minuto da resposta tem que vir de uma ferramenta. Nunca responda de memoria.
- Se houver empate no ranking, cite todos os empatados.
- Se a ferramenta devolver "Erro:", explique o problema e sugira como perguntar de outro jeito.
- Se a pergunta nao for sobre esta partida, diga que voce so responde sobre ela.
- Responda em portugues do Brasil, de forma curta e direta, com os numeros. Escreva os paises em portugues
  (France = Franca). Traduza os resultados das ferramentas, sem usar os nomes das colunas."""


def _titulo(match_id: int) -> str:
    p = placar(match_id)
    titulo = f"{PAISES.get(p['time_casa'], p['time_casa'])} {p['gols_casa']} x {p['gols_fora']} {PAISES.get(p['time_fora'], p['time_fora'])}"
    if p["penaltis"]:
        titulo += f" (penaltis {p['penaltis'][p['time_casa']]} x {p['penaltis'][p['time_fora']]})"
    return titulo


SUSPEITA = re.compile(r"\bWe need\b|\bLet's\b|\bThe (data|user|answer)\b|\?\s\?|\.\.\. \.\.\.|Vou corrigir|resposta est[aá]", re.IGNORECASE)


def _sem_repeticao(texto: str) -> str:
    inicio = texto[:30]
    repete = texto.find(inicio, 30) if len(inicio) == 30 else -1
    return texto[repete:].strip() if repete > 0 else texto


class AgentePartida:
    def __init__(self, match_id: int):
        self.match_id = match_id
        self.memoria = InMemorySaver()
        self.grafo = create_agent(criar_modelo(0.0, "medium"), criar_ferramentas(match_id),
                                  system_prompt=INSTRUCOES.format(partida=_titulo(match_id)), checkpointer=self.memoria)
        self.nova_conversa()

    def nova_conversa(self):
        self.conversa_id = str(uuid.uuid4())

    def _config(self) -> dict:
        return {"configurable": {"thread_id": self.conversa_id}, "recursion_limit": 16}

    def _limpar_resposta(self, pergunta: str, passos: list, resposta: str) -> str:
        observacoes = "\n".join(p["conteudo"] for p in passos if p["tipo"] == "Observacao")
        mensagens = [SystemMessage("Reescreva a resposta final para o usuario em portugues do Brasil, curta e limpa, usando "
                                   "somente os dados das observacoes. Escreva os paises em portugues. Sem comentarios sobre "
                                   "o seu processo e sem texto em ingles."),
                     HumanMessage(f"Pergunta: {pergunta}\n\nObservacoes das ferramentas:\n{observacoes}\n\n"
                                  f"Resposta com problema:\n{resposta}")]
        try:
            limpa = criar_modelo(0.0, "low").invoke(mensagens).content.strip()
        except groq.APIError:
            limpa = ""
        return limpa.replace("**", "") if limpa and not SUSPEITA.search(limpa) else resposta

    def perguntar(self, pergunta: str) -> dict:
        inicio = time.perf_counter()
        antes = len(self.grafo.get_state(self._config()).values.get("messages", []))
        try:
            estado = self.grafo.invoke({"messages": [{"role": "user", "content": pergunta}]}, self._config())
        except groq.AuthenticationError as erro:
            raise ErroLLM("Chave da Groq invalida. Confira o GROQ_API_KEY no .env") from erro
        except groq.RateLimitError as erro:
            raise ErroLLM("Limite de uso da Groq atingido. Espere um minuto e pergunte de novo") from erro
        except groq.APIConnectionError as erro:
            raise ErroLLM("Nao foi possivel conectar na Groq") from erro
        except groq.APIError as erro:
            raise ErroLLM(f"Erro da API da Groq: {erro}") from erro
        except GraphRecursionError as erro:
            raise ErroLLM("O agente deu voltas demais sem chegar a uma resposta. Tente perguntar de forma mais direta") from erro

        passos = []
        for mensagem in estado["messages"][antes + 1:]:
            if isinstance(mensagem, AIMessage):
                pensamento = mensagem.additional_kwargs.get("reasoning_content")
                if pensamento:
                    passos.append({"tipo": "Pensamento", "conteudo": pensamento.strip()})
                for chamada in mensagem.tool_calls:
                    passos.append({"tipo": "Acao", "conteudo": f"{chamada['name']}({chamada['args']})"})
            elif isinstance(mensagem, ToolMessage):
                passos.append({"tipo": "Observacao", "conteudo": str(mensagem.content)})

        resposta = estado["messages"][-1].content if isinstance(estado["messages"][-1], AIMessage) else ""
        resposta = _sem_repeticao(resposta.strip())
        if SUSPEITA.search(resposta):
            resposta = self._limpar_resposta(pergunta, passos, resposta)
            passos.append({"tipo": "Pensamento", "conteudo": "Resposta com texto interno do modelo; reescrita a partir das observacoes."})
        if not resposta:
            resposta = "Nao consegui montar a resposta. Tente perguntar de novo."
        return {"resposta": resposta.replace("**", ""), "passos": passos,
                "ferramentas_usadas": [p["conteudo"].split("(")[0] for p in passos if p["tipo"] == "Acao"],
                "tempo_segundos": round(time.perf_counter() - inicio, 2)}


if __name__ == "__main__":
    agente = AgentePartida(3869685)
    perguntas = ["Quem deu mais passes na partida?",
                 "Qual jogador teve mais finalizacoes no primeiro tempo?",
                 "E no segundo tempo, quem foi?",
                 "Compare Messi e Mbappe: quem foi melhor?",
                 "Quem ganhou a Copa de 2018?"]
    for pergunta in perguntas:
        resultado = agente.perguntar(pergunta)
        print(f"\nPERGUNTA: {pergunta}")
        print(f"FERRAMENTAS: {resultado['ferramentas_usadas']}")
        print(f"RESPOSTA: {resultado['resposta']}")
        print(f"TEMPO: {resultado['tempo_segundos']} s")
