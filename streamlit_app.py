import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.agente import AgentePartida
from app.dados import PartidaNaoEncontrada
from app.estatisticas import JogadorAmbiguo, estatisticas_times, eventos_principais, placar, tabela_jogadores
from app.llm import PAISES, ErroLLM, analisar_jogador, narrar_partida, resumir_partida

PARTIDAS_EXEMPLO = {3869685: "Final da Copa 2022: Argentina x França", 3869519: "Semifinal 2022: Argentina x Croácia",
                    3869552: "Semifinal 2022: França x Marrocos", 3869684: "3º lugar 2022: Croácia x Marrocos"}
COR_CASA, COR_FORA = "#257de0", "#f47230"
ESTATISTICAS = {"passes": "Passes", "passes_certos": "Passes certos", "precisao_passes": "Precisão de passes (%)",
                "finalizacoes": "Finalizações", "finalizacoes_no_alvo": "Finalizações no alvo", "gols": "Gols",
                "assistencias": "Assistências", "passes_para_finalizacao": "Passes para finalização",
                "desarmes": "Desarmes", "interceptacoes": "Interceptações", "dribles_certos": "Dribles certos",
                "faltas_cometidas": "Faltas cometidas", "minutos": "Minutos jogados"}
PERIODOS = {0: "Jogo inteiro", 1: "1º tempo", 2: "2º tempo", 3: "1º tempo da prorrogação", 4: "2º tempo da prorrogação"}
TIPOS = {"Gol": "gol", "Cartão": "cartao", "Substituição": "substituicao"}
PERGUNTAS_EXEMPLO = ["Quem deu mais passes na partida?", "Qual jogador teve mais finalizações no primeiro tempo?",
                     "Compare Messi e Mbappé.", "Quais cartões a França recebeu e em que minuto?"]

st.set_page_config(page_title="Análise de Partidas de Futebol", page_icon="⚽", layout="wide")


def pais(nome: str) -> str:
    return PAISES.get(nome, nome)


def cores(match_id: int) -> dict:
    p = placar(match_id)
    return {pais(p["time_casa"]): COR_CASA, pais(p["time_fora"]): COR_FORA}


def acentos(texto) -> str:
    if not isinstance(texto, str):
        return ""
    for errado, certo in (("penalti", "pênalti"), ("pe esquerdo", "pé esquerdo"), ("pe direito", "pé direito"),
                          ("cabeca", "cabeça"), ("de meio voleio", "de meio-voleio")):
        texto = texto.replace(errado, certo)
    return texto


def grafico_barras(tabela: pd.DataFrame, coluna: str, cor_por: str, mapa_cores: dict, titulo: str):
    tabela = tabela.assign(**{cor_por: tabela[cor_por].map(pais)})
    figura = px.bar(tabela, x=coluna, y="jogador", orientation="h", color=cor_por, color_discrete_map=mapa_cores,
                    text=coluna, labels={coluna: ESTATISTICAS.get(coluna, coluna), "jogador": "", cor_por: ""})
    figura.update_traces(marker_line_width=0, textposition="outside", cliponaxis=False)
    figura.update_layout(title=titulo, height=60 + 32 * len(tabela), bargap=0.35, margin=dict(l=10, r=40, t=50, b=10),
                         yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=1.08, x=0))
    figura.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)")
    st.plotly_chart(figura, width="stretch")


def carregar(match_id: int):
    try:
        return placar(match_id)
    except PartidaNaoEncontrada as erro:
        st.error(str(erro))
    except ConnectionError as erro:
        st.error(f"Sem acesso aos dados da StatsBomb: {erro}")
    st.stop()


with st.sidebar:
    st.header("⚽ Partida")
    exemplo = st.selectbox("Partidas de exemplo", list(PARTIDAS_EXEMPLO), format_func=lambda m: f"{m} - {PARTIDAS_EXEMPLO[m]}")
    match_id = int(st.number_input("ID da partida (StatsBomb)", min_value=1, value=exemplo, step=1))
    st.caption("Qualquer ID dos dados abertos da StatsBomb funciona. Os de exemplo são da Copa de 2022.")
    st.divider()
    st.caption("Dados: StatsBomb Open Data · LLM: Groq (openai/gpt-oss-120b)")

with st.spinner("Carregando a partida..."):
    p = carregar(match_id)
    jogadores = tabela_jogadores(match_id)
mapa_cores = cores(match_id)
casa, fora = p["time_casa"], p["time_fora"]

st.title(f"{pais(casa)} {p['gols_casa']} x {p['gols_fora']} {pais(fora)}")
legenda = []
if p["prorrogacao"]:
    legenda.append("após prorrogação")
if p["penaltis"]:
    legenda.append(f"pênaltis {p['penaltis'][casa]} x {p['penaltis'][fora]}")
if p["vencedor"]:
    legenda.append(f"vencedor: {pais(p['vencedor'])}")
st.caption(" · ".join(legenda) + f" · match_id {match_id}")

times_est = estatisticas_times(match_id)
colunas = st.columns(5)
for coluna, (chave, rotulo) in zip(colunas, [("finalizacoes", "Finalizações"), ("finalizacoes_no_alvo", "No alvo"),
                                            ("xg", "xG"), ("participacao_nos_passes", "Posse aprox. (%)"),
                                            ("precisao_passes", "Acerto de passes (%)")]):
    coluna.metric(rotulo, f"{times_est[casa][chave]} x {times_est[fora][chave]}")

aba_eventos, aba_jogador, aba_comparar, aba_textos, aba_agente = st.tabs(
    ["📋 Eventos", "👤 Jogadores", "⚖️ Comparação", "📝 Resumo e narração", "🤖 Agente"])

with aba_eventos:
    filtro1, filtro2, filtro3 = st.columns(3)
    tipos = filtro1.multiselect("Tipo de evento", list(TIPOS), default=list(TIPOS))
    times_filtro = filtro2.multiselect("Time", [casa, fora], default=[casa, fora], format_func=pais)
    periodos_jogo = [PERIODOS[i] for i in (1, 2, 3, 4) if i <= (4 if p["prorrogacao"] else 2)]
    periodo_filtro = filtro3.multiselect("Período", periodos_jogo, default=periodos_jogo)

    eventos = pd.DataFrame(eventos_principais(match_id, [TIPOS[t] for t in tipos]) if tipos else [])
    if eventos.empty:
        st.info("Nenhum evento com esses filtros.")
    else:
        eventos["periodo"] = eventos["periodo"].str.replace("1o", "1º").str.replace("2o", "2º").str.replace("prorrogacao", "prorrogação")
        eventos = eventos[eventos["time"].isin(times_filtro) & eventos["periodo"].isin(periodo_filtro)].copy()
        eventos["time"] = eventos["time"].map(pais)
        eventos["detalhe"] = eventos["detalhe"].map(acentos)
        eventos["assistencia"] = eventos["assistencia"].fillna("")
        eventos["tipo"] = eventos["tipo"].map({"Gol": "Gol", "Gol contra": "Gol contra", "Cartao amarelo": "Cartão amarelo",
                                               "Segundo amarelo": "Segundo amarelo", "Cartao vermelho": "Cartão vermelho",
                                               "Substituicao": "Substituição"})
        if eventos.empty:
            st.info("Nenhum evento com esses filtros.")
        else:
            linha = px.scatter(eventos, x="minuto", y="time", color="time", symbol="tipo",
                               color_discrete_map=mapa_cores, hover_name="jogador",
                               hover_data={"minuto_texto": True, "detalhe": True, "minuto": False, "time": False},
                               labels={"minuto": "Minuto", "tipo": "Evento", "time": "Time"},
                               symbol_map={"Gol": "star", "Cartão amarelo": "square", "Cartão vermelho": "x",
                                           "Substituição": "triangle-up", "Gol contra": "star-open", "Segundo amarelo": "square-x"})
            linha.update_traces(marker=dict(size=14, line=dict(width=2, color="white")))
            linha.update_layout(title="Linha do tempo da partida", height=280, margin=dict(l=10, r=10, t=50, b=10))
            for fim in (45, 90, 105) if p["prorrogacao"] else (45,):
                linha.add_vline(x=fim + 0.5, line_dash="dot", line_color="gray", opacity=0.5)
            st.plotly_chart(linha, width="stretch")
            linha.update_yaxes(title=None)
            tabela = eventos[["minuto_texto", "periodo", "time", "tipo", "jogador", "detalhe", "assistencia"]].copy()
            st.dataframe(tabela.rename(columns={"minuto_texto": "Minuto", "periodo": "Período", "time": "Time", "tipo": "Evento",
                                                "jogador": "Jogador", "detalhe": "Detalhe", "assistencia": "Assistência"}),
                         hide_index=True, width="stretch")
            gols = eventos[eventos["tipo"] == "Gol"]
            st.caption(f"{len(eventos)} eventos · {len(gols)} gols no filtro atual")

with aba_jogador:
    st.subheader("Perfil do jogador")
    escolhido = st.selectbox("Jogador", jogadores["jogador"].tolist(),
                             index=int(jogadores["jogador"].tolist().index("Lionel Messi")) if "Lionel Messi" in jogadores["jogador"].values else 0,
                             format_func=lambda j: f"{j} ({pais(jogadores.set_index('jogador').loc[j, 'time'])})")
    perfil = jogadores[jogadores["jogador"] == escolhido].iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("Minutos jogados", int(perfil["minutos"]))
    m2.metric("Passes (acerto)", f"{perfil['passes']} ({perfil['precisao_passes']}%)")
    m3.metric("Finalizações (no alvo)", f"{perfil['finalizacoes']} ({perfil['finalizacoes_no_alvo']})")
    m4, m5, m6 = st.columns(3)
    m4.metric("Gols", int(perfil["gols"]))
    m5.metric("Assistências", int(perfil["assistencias"]))
    m6.metric("Desarmes", int(perfil["desarmes"]))

    numeros = pd.DataFrame({"jogador": [ESTATISTICAS[c] for c in ESTATISTICAS if c not in ("minutos", "precisao_passes", "passes", "passes_certos")],
                            "valor": [int(perfil[c]) for c in ESTATISTICAS if c not in ("minutos", "precisao_passes", "passes", "passes_certos")]})
    numeros["time"] = perfil["time"]
    grafico_barras(numeros.rename(columns={"valor": "quantidade"}), "quantidade", "time", mapa_cores,
                   f"Números de {escolhido} na partida")

    if st.button("🧠 Gerar análise da atuação com IA", key="botao_analise"):
        with st.spinner("A IA está analisando o jogador (pode levar uns 30 segundos)..."):
            try:
                st.session_state[f"analise_{match_id}_{escolhido}"] = analisar_jogador(match_id, perfil["nome_completo"])
            except (ErroLLM, JogadorAmbiguo) as erro:
                st.error(str(erro))
    analise = st.session_state.get(f"analise_{match_id}_{escolhido}")
    if analise:
        st.info(analise["analise"])
        st.caption(f"{analise['modelo']} · {analise['tempo_segundos']} s")

    st.divider()
    st.subheader("Ranking da partida")
    r1, r2, r3 = st.columns(3)
    estatistica = r1.selectbox("Estatística", list(ESTATISTICAS), format_func=ESTATISTICAS.get)
    opcoes_periodo = [0, 1, 2] + ([3, 4] if p["prorrogacao"] else [])
    periodo = r2.selectbox("Período", opcoes_periodo, format_func=PERIODOS.get, disabled=estatistica == "minutos")
    quantidade = r3.slider("Quantidade de jogadores", 5, 20, 10)
    base = tabela_jogadores(match_id, periodo or None) if estatistica != "minutos" else jogadores
    ranking = base[base[estatistica] > 0].sort_values(estatistica, ascending=False).head(quantidade)
    if ranking.empty:
        st.info("Nenhum jogador registrou essa estatística nesse período.")
    else:
        grafico_barras(ranking, estatistica, "time", mapa_cores, f"{ESTATISTICAS[estatistica]} · {PERIODOS[periodo if estatistica != 'minutos' else 0]}")

    with st.expander("Tabela completa (clique no nome da coluna para ordenar)"):
        completa = jogadores.drop(columns="nome_completo").copy()
        completa["time"] = completa["time"].map(pais)
        st.dataframe(completa.rename(columns={"jogador": "Jogador", "time": "Time", **ESTATISTICAS}), hide_index=True,
                     width="stretch")

with aba_comparar:
    st.subheader("Comparação entre dois jogadores")
    lista = jogadores["jogador"].tolist()
    c1, c2, c3 = st.columns(3)
    jogador_a = c1.selectbox("Jogador A", lista, index=lista.index("Lionel Messi") if "Lionel Messi" in lista else 0)
    jogador_b = c2.selectbox("Jogador B", lista, index=lista.index("Kylian Mbappé") if "Kylian Mbappé" in lista else 1)
    periodo_cmp = c3.selectbox("Período ", opcoes_periodo, format_func=PERIODOS.get)
    if jogador_a == jogador_b:
        st.warning("Escolha dois jogadores diferentes.")
    else:
        base = tabela_jogadores(match_id, periodo_cmp or None).set_index("jogador").loc[[jogador_a, jogador_b]]
        metricas = [c for c in ESTATISTICAS if c in base.columns and c not in ("minutos", "precisao_passes")]
        figura = go.Figure()
        for nome, cor in ((jogador_a, COR_CASA), (jogador_b, COR_FORA)):
            figura.add_bar(y=[ESTATISTICAS[c] for c in metricas], x=[base.loc[nome, c] for c in metricas], name=nome,
                           orientation="h", marker_color=cor, marker_line_width=0, text=[base.loc[nome, c] for c in metricas],
                           textposition="outside", cliponaxis=False)
        figura.update_layout(barmode="group", height=520, bargap=0.3, bargroupgap=0.1, yaxis=dict(autorange="reversed"),
                             title=f"{jogador_a} x {jogador_b} · {PERIODOS[periodo_cmp]}", legend=dict(orientation="h", y=1.06, x=0),
                             margin=dict(l=10, r=40, t=60, b=10))
        figura.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)")
        st.plotly_chart(figura, width="stretch")

        tabela = pd.DataFrame({"Estatística": [ESTATISTICAS[c] for c in metricas + ["precisao_passes"]],
                               jogador_a: [base.loc[jogador_a, c] for c in metricas + ["precisao_passes"]],
                               jogador_b: [base.loc[jogador_b, c] for c in metricas + ["precisao_passes"]]})
        tabela["Vantagem"] = ["empate" if a == b else jogador_a if a > b else jogador_b
                              for a, b in zip(tabela[jogador_a], tabela[jogador_b])]
        st.dataframe(tabela, hide_index=True, width="stretch")
        st.caption(f"Times: {jogador_a} ({pais(base.loc[jogador_a, 'time'])}) · {jogador_b} ({pais(base.loc[jogador_b, 'time'])}). "
                   "Faltas cometidas: quem tem mais aparece como vantagem, mas aqui menos é melhor.")

with aba_textos:
    col_resumo, col_narracao = st.columns(2)
    with col_resumo:
        st.subheader("Resumo da partida")
        if st.button("📝 Gerar resumo"):
            with st.spinner("Gerando e revisando o resumo..."):
                try:
                    st.session_state[f"resumo_{match_id}"] = resumir_partida(match_id)
                except ErroLLM as erro:
                    st.error(str(erro))
        resumo = st.session_state.get(f"resumo_{match_id}")
        if resumo:
            st.write(resumo["resumo"])
            st.caption(f"{resumo['modelo']} · {resumo['tempo_segundos']} s")
            with st.expander("Ver o rascunho antes da revisão"):
                st.write(resumo["rascunho"])
    with col_narracao:
        st.subheader("Narração personalizada")
        estilo = st.radio("Estilo", ["formal", "humoristico", "tecnico"], horizontal=True,
                          format_func={"formal": "Formal", "humoristico": "Humorístico", "tecnico": "Técnico"}.get)
        if st.button("🎙️ Gerar narração"):
            with st.spinner("Narrando e revisando (pode levar até 1 minuto)..."):
                try:
                    st.session_state[f"narracao_{match_id}_{estilo}"] = narrar_partida(match_id, estilo)
                except ErroLLM as erro:
                    st.error(str(erro))
        narracao = st.session_state.get(f"narracao_{match_id}_{estilo}")
        if narracao:
            st.write(narracao["narracao"])
            st.caption(f"{narracao['modelo']} · {narracao['tempo_segundos']} s")
            with st.expander("Ver o rascunho antes da revisão"):
                st.write(narracao["rascunho"])

with aba_agente:
    st.subheader("Pergunte sobre a partida")
    st.caption("Agente ReAct (LangChain) com ferramentas que consultam os dados. Ele lembra das perguntas anteriores da conversa.")
    chave = f"agente_{match_id}"
    if chave not in st.session_state:
        try:
            st.session_state[chave] = AgentePartida(match_id)
        except ErroLLM as erro:
            st.error(str(erro))
            st.stop()
        st.session_state[f"historico_{match_id}"] = []
    agente = st.session_state[chave]
    historico = st.session_state[f"historico_{match_id}"]

    st.caption("Perguntas de exemplo:")
    pergunta_botao = None
    for i in range(0, len(PERGUNTAS_EXEMPLO), 2):
        for coluna, exemplo_pergunta in zip(st.columns(2), PERGUNTAS_EXEMPLO[i:i + 2]):
            if coluna.button(exemplo_pergunta, width="stretch"):
                pergunta_botao = exemplo_pergunta
    if st.button("🗑️ Nova conversa"):
        agente.nova_conversa()
        historico.clear()
        st.rerun()

    conversa = st.container()
    pergunta = st.chat_input("Ex.: Quem fez mais desarmes no segundo tempo?") or pergunta_botao
    if pergunta:
        with st.spinner("O agente está pensando e consultando os dados..."):
            try:
                resultado = agente.perguntar(pergunta)
                historico.append({"pergunta": pergunta, **resultado})
            except ErroLLM as erro:
                historico.append({"pergunta": pergunta, "resposta": f"⚠️ {erro}", "passos": [], "tempo_segundos": 0})

    with conversa:
        for item in historico:
            with st.chat_message("user"):
                st.write(item["pergunta"])
            with st.chat_message("assistant"):
                st.markdown(item["resposta"].replace("$", "\\$"))
                if item["passos"]:
                    with st.expander(f"Raciocínio do agente ({len([p for p in item['passos'] if p['tipo'] == 'Acao'])} ações · {item['tempo_segundos']} s)"):
                        for passo in item["passos"]:
                            rotulo = {"Pensamento": "💭 Pensamento", "Acao": "🔧 Ação", "Observacao": "👀 Observação"}[passo["tipo"]]
                            st.markdown(f"**{rotulo}**")
                            st.code(passo["conteudo"][:1500], language=None, wrap_lines=True)
