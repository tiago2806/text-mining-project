# Revisão dos markdowns do Notebook 2

Ficheiro de trabalho (não é para entregar). Feito a 2026-12-14 sobre a versão do commit `56ce04c`. Os números de célula são os do Jupyter a contar do 0 (a célula do título é a 0).

**Legenda:** 🔴 erro (número errado, contradição, coisa que não existe) · 🟠 desatualizado ou incompleto · 🟡 soa a AI ou está pouco natural · ⚪ gramática ou formatação.

Primeiro tratar os 🔴, depois os 🟠. Os 🟡 e ⚪ podem ir sendo corrigidos à medida.

---

## 0. Antes de tudo: o notebook não foi corrido de cima a baixo

Os contadores de execução estão fora de ordem (por exemplo, a célula 62 tem `[8]` e a 65 tem `[25]`; a 102 tem `[11]`), e a célula 112 (langdetect) nunca foi executada nesta versão. O output da célula 148 ainda mostra os nomes antigos dos ficheiros (`train_for_sentiment_analysis.pkl`), que já não são os do código. **No fim das correções: Restart & Run All**, e só depois confirmar os números citados nos markdowns.

---

## 1. Erros a corrigir (🔴)

| Célula | Secção | Problema | Sugestão |
|---|---|---|---|
| 35 | 2.5 Obs. | Falta fechar o `**` em "**rock and country have a lot less (~ 8%)." Aparece como asteriscos no notebook. | `**rock and country have far fewer (about 8%)**.` |
| 32 | 2.5 | Diz `has_feature`, mas a coluna chama-se `has_features`. | Ver a reescrita na secção 3 abaixo. |
| 96 | 3.4 Obs. | "(see References)" para a marca de água do Genius, mas não há nenhuma referência sobre isso na Secção 8. | Pôr uma fonte ou retirar a frase. Uma notícia não é peer-reviewed, por isso sugiro escrever: "This may be a watermark added by the lyrics website, but we could not confirm it." |
| 105 | 4.3 | "the VADER scores come from the commented cell below", mas **não existe** nenhuma célula com VADER no NB02. O exemplo "ten `love` and nine `hate` still score 0.89" fica sem prova. | Acrescentar a célula comentada com esse cálculo, ou apagar a frase e dizer que o exemplo é mostrado no NB04 (Secção 3.1). |
| 113 | 4.4 Obs. | "the remaining 4" está errado: o output mostra **9** textos que não foram detetados como inglês (4 no train e 5 no test). Falta também uma palavra em "the 14000 in the sample". | "13,991 of the 14,000 sampled texts (99.9%) were detected as English. The 9 others, 4 of which are shown above, are English lyrics that `langdetect` could not classify reliably (very short texts or repeated sounds)." |
| 134 | 6.1 Obs. | Os 14% contam duas vezes a mesma descida. A normalização já faz 243k → 224k; a lematização só faz **224k → 208k (≈7%)**. O 2.º ponto volta a explicar o aumento das contrações, que já está no 1.º. | 2.º ponto: "**Lemmatization** reduces the vocabulary by a further 7% (from about 224,000 to 208,000 distinct words), because the inflected forms of a word (`loves`, `loved`, `loving`) become one word (`love`)." Confirmar os valores depois do Run All. |
| 149 | 7 Conclusão | Repete os "about 14%" errados da 6.1. | "lemmatization reduces the vocabulary by about 7%". |
| 149 | 7 Conclusão | "Notebook 3 compares these two versions with the cleaned, non-lemmatized lyrics": já são **quatro** versões (falta `lyrics_normalized`). | "Notebook 3 compares four versions: `lyrics_cleaned`, `lyrics_normalized`, `lyrics_lemmatized_with_stopwords` and `lyrics_lemmatized_no_stopwords`." |
| 149 | 7 Conclusão | "Web elements are rare (about 0.3% of the texts)": este número não aparece em lado nenhum do notebook. | Confirmar no output da 3.3 ou retirar o número. |

---

## 2. Desatualizado ou incompleto (🟠)

| Célula | Secção | Problema | Sugestão |
|---|---|---|---|
| 31 | 2.4 Obs. | O ponto "Collaborations" não diz o que se fez com isso (a 2.5 cria `has_features`). | Acrescentar: "This is why we create a binary `has_features` flag in Section 2.5." |
| 31 | 2.4 Obs. | `views` tem "massive range" mas não há decisão nenhuma. | "...so it is analysed on a log scale (Section 2.6)." |
| 66 | 3.1.2 | A célula começa com as observações da tabela da **3.1.1** (medianas por género), mas está debaixo do título 3.1.2. | Passar o 1.º parágrafo para uma célula "Observations" a seguir à tabela da 3.1.1 (depois da célula 65). A 3.1.2 começa no "There are two usual ways...". |
| 68 | 3.1.2 Obs. | Usa um resultado do NB03 (5.5) que ainda está [TO FILL]. | Confirmar depois de o NB03 estar fechado. |
| 130 | 5.4 Obs. | "the number printed above": melhor escrever os números. | "88 texts with conflicting genres and 79 same-genre copies were removed (134,609 songs remain). 139 texts appear in both train and test." Confirmar depois do Run All. |
| 147 | Saving | Pendente da pergunta ao professor sobre o tamanho dos pickles (~2 GB). | Depois da resposta. |
| 149 | 7 Conclusão | Faltam decisões que o notebook tomou: `has_features` (2.5), o título como input (2.6), os números mantidos como tokens (3.5), a correção do `е` cirílico (3.4), o `misc` não ser música (aviso para o NB04). | Um ponto curto para cada um. |
| 150 | 8 Ref. | Não estão por ordem alfabética (Hutto aparece primeiro). O Shuyo e o Unicode não são peer-reviewed (está na lista de perguntas para o professor). | Ordenar por apelido e usar o mesmo formato do NB01. |
| 151 | 9 Anexo | A normalização NFKD aparece no TM01 (aulas), por isso talvez não precise de teoria. | Deixar só a parte das letras cirílicas. Ou manter e não mexer, se preferires não arriscar. |

---

## 3. Soa a AI ou está pouco natural (🟡)

O NB02 está bem escrito em geral, sobretudo a partir da Secção 3. As partes que soam mais a AI são as **frases de introdução genéricas** das Secções 1, 2 e 4 ("It is important to...", "to ensure...", "In this section, we'll...") e os **negritos a mais**. As observações mais recentes (3.2 a 3.5, 6.2) já soam naturais.

| Célula | Texto atual | Porquê | Sugestão |
|---|---|---|---|
| 1 | "...which keeps sentiment related features like punctuation for example." | Frase arrastada. | "...one for genre classification and one for sentiment analysis, which keeps punctuation, capitals and line breaks." |
| 14 | "Before moving to the exploratory analysis of our data, it is important to understand what are the variables we will be working with." | Abertura genérica e erro de ordem ("what are"). | "The datasets have the following columns:" |
| 14 | `year`: "Year the song was launched in." / `views`: "on an online music service" | "launched" não é usado para músicas; o NB01 diz que os dados vêm do Genius. | "Release year." / "Number of page views of the song on the lyrics website (probably Genius)." |
| 17 | "It is important to analyse... could bias our machine learning model toward the majority classes. The model might try to minimize its error rate failing to properly learn..." | Explicação de manual, e a última frase está gramaticalmente partida. | "We check how the songs are distributed across genres. If some genres are much larger than others, a model can get a good accuracy by mostly predicting the large ones and still fail on the small ones." |
| 22 | "...to ensure our datasets are reliable and also to identify any immediate cleaning requirements." | Típico de AI. | "We check the size of both datasets, the data types and the missing values." |
| 31 | "We will try to verify the existence of duplicate records, if that is the case." | Pouco natural. | "This suggests duplicated lyrics, which we check in Section 2.7." |
| 31 | "an empty bracket `{}`" | `{}` são chavetas. | "an empty set `{}`" |
| 32 | "We thought it would be great to add the `has_feature` in our modelling since it could help predict a music genre and it doesn't contain any names." | Informal ("great") e nome da coluna errado. | "The `features` column has the names of the featured artists, which we do not use for the same reason as the `artist` column (Section 2.6). We keep only whether a song has a featured artist: `has_features` is 1 if it has at least one and 0 otherwise." |
| 41 | O "**Decision:**" está no meio da lista e parte-a em duas. | Formatação. | Passar a Decision para dentro do ponto do Genius English Translations, ou para o fim da lista. |
| 44 | "In the table, the percentage is the share of the titles with that word that belong to the genre." | Repete a frase da célula 42. | Apagar. |
| 100 | "...which ruins its ability to learn patterns." | Exagerado. | "...would count `love,` and `love` as two different words." |
| 100 | Título "Train and Test set" | Diferente do índice ("Sets"). | "Train and Test Sets" |
| 101 | "In the first place, we will start by making copies..." | Redundante. | "We make separate copies of the train and test sets, because classification and sentiment analysis need different cleaning." |
| 104 | "To answer the guideline's question: we did **not** split..." | Soa a resposta de exame. | "The project guidelines ask whether songs should be split into sections. We did **not** do it: ..." |
| 105 | "**Why keep the lines** VADER adds up..." | Faltam os dois pontos e o título está colado à frase. | "**Why keep the lines:** VADER adds up..." |
| 111 | "In this section, we'll check... Then, we'll decide how to handle them based on the results." | Abertura genérica. | "We check whether some lyrics are not in English. Running `langdetect` on all ~168,000 texts would be slow, so we use a random sample of 7,000 train and 7,000 test songs." |
| 113 | "**Decision:** we will not change anything based on the language" | Falta o ponto final; muito seco. | "**Decision:** no texts are removed or changed because of their language." |
| 130 | "a remaster a live version or a cover" / "Test rows can't be removed, this isn't a leak:" | Falta uma vírgula; vírgula a separar duas frases. | "a remaster, a live version or a cover" / "Test rows can't be removed, and this isn't a leak: ..." |
| 131 | Os três pontos com pergunta a negrito + resposta em itálico. | Formato muito "AI". | Um parágrafo simples: "We explore the vocabulary of the classification lyrics: how much each preprocessing step changes it (6.1), which words and bigrams are frequent or typical in each genre (6.2), and how many words are rare (6.3). Each result motivates a choice tested in Notebook 3." |

---

## 4. Consistência (⚪), para fazer no fim de uma vez

- **Nome da métrica:** aparece "macro-F1 score", "macro F1" e "Macro F1". Escolher **Macro F1** (como o NB03).
- **Títulos das observações:** "##### **Observations:**" (célula 20), "**Observations:**" e "**Observations**". Usar sempre `**Observations**`, e `**Decision:**` no mesmo formato.
- **Contrações:** algumas células usam "isn't / don't / they're / we'll" e outras não. Num relatório, sem contrações fica mais consistente.
- **Negrito:** em várias células há 4 ou 5 negritos por parágrafo (por exemplo, 2.3, 4, 6.1). Deixar só o resultado principal de cada parágrafo.
- **Linha partida a meio:** a célula 136 parte a frase em "across the / training set". No Jupyter fica bem, mas no código fonte fica estranho.

---

## O que já está bom (não mexer)

- 2.7 (duplicados), 3.1.3, 3.2, 3.3, 3.4, 3.5, 5.1, 6.2, 6.3: explicam a decisão e o porquê, com números.
- A tabela da 4.3 (classificação vs sentimento) está muito clara. Só falta resolver o problema da "commented cell".
- O anexo segue o formato pedido.
