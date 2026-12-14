# Inventário de técnicas, anexos e referências

Documento de trabalho (não é para entregar). Feito a 2026-12-13 a partir dos notebooks, dos notebooks das aulas (TM01–TM08) e dos slides em `Powerpoints/`.

**Como ler a coluna "Aulas":** ✅ dada nas aulas (não precisa de teoria; citar é opcional) · ⚠️ só mencionada de passagem · ❌ não dada (precisa de anexo com teoria e referência).

As referências marcadas com 🔎 são sugestões minhas. Confirmem cada uma (título, revista, ano) no Google Scholar antes de as pôr no notebook.

---

## Notebook 1: Introdução

Já tem lista de referências. São todas peer-reviewed (revistas ou atas de conferências).

| Referência | Também devia aparecer em |
|---|---|
| Hutto & Gilbert (2014), VADER | NB02 (já está), NB04 |
| Brand, Acerbi & Mesoudi (2019) | NB04 (hipótese da RQ2) |
| DeWall et al. (2011) | NB04 (RQ2) |
| Interiano et al. (2018) | NB04 (RQ2 / RQ3) |
| Mayer, Neumayer & Rauber (2008) | annex_dense_features (rima e estilo) |
| Fell & Sporleder (2014) | NB03 (confusão entre géneros) |
| Tsaptsinos (2017) | NB03 (comparar o nosso resultado) |
| Stamatatos (2009) | NB03 5.4 (manter as stopwords) |

**Problemas:**
- "TextBlob" é referido sem citação. Não tem artigo peer-reviewed (é software de S. Loria), por isso basta nomeá-lo como biblioteca.
- O Abstract tem números do NB03 (0.54 / 0.55) e do NB04 que têm de ser confirmados no fim.

---

## Notebook 2: Exploração e pré-processamento

| Técnica | Secção | Aulas | Anexo? | Referência |
|---|---|---|---|---|
| Regex, limpeza | 4.2 | ✅ TM01 | não | — |
| Normalização Unicode (NFKD, acentos) | 4.2 | ✅ TM01 usa `unicodedata` | **talvez não** | Unicode Annex #15 |
| Letras cirílicas parecidas (*confusables*) | 3.4 | ❌ | sim (já existe) | Unicode TS #39 |
| Expansão de contrações | 5 | ✅ TM03, TM07 | não | — |
| Lematização com POS tags | 5 | ✅ TM02 | não | — |
| Remoção de stopwords (NLTK) | 5.3 | ✅ TM02 | não | — |
| Deteção de língua (`langdetect`) | 4.4 | ❌ | sim (já existe) | Shuyo (2010); Cavnar & Trenkle (1994) |
| Lei de Zipf / palavras raras | 6.3 | ✅ slides 03 | não | 🔎 Zipf (1949) é opcional |

**Problemas:**
- **Fontes que não são peer-reviewed:** Shuyo (2010) é software, e os dois documentos Unicode são normas técnicas. As guidelines pedem só fontes peer-reviewed. Sugestão: manter Cavnar & Trenkle como referência teórica do `langdetect` e tratar Shuyo e Unicode como "documentação técnica" (perguntar ao professor se isso é aceite).
- A normalização NFKD aparece no TM01, por isso pode sair do anexo. Fica só a parte das letras cirílicas.
- O formato da referência VADER é diferente do NB01. Uniformizar (por exemplo, APA 7 em todos os notebooks).

---

## Notebook 3: Vetorização e modelação

**Não tem secção de referências nem anexo.** É o notebook com mais técnicas fora das aulas.

| Técnica | Secção | Aulas | Anexo? | Referência sugerida |
|---|---|---|---|---|
| BoW, TF-IDF | 3.2–3.3 | ✅ slides 03 | não | — |
| `sublinear_tf`, `min_df`, `max_features` | 5.2–5.3 | ✅ slides 03 | não | — |
| Word2Vec (skip-gram, CBOW) | 3.4 | ✅ TM05 | não | 🔎 Mikolov et al. (2013), opcional |
| Doc2Vec | 3.5 | ✅ TM05 | não | 🔎 Le & Mikolov (2014), opcional |
| GloVe | 3.6 | ✅ TM05 | não | 🔎 Pennington, Socher & Manning (2014), opcional |
| Multinomial NB, Logistic Regression | 3 | ✅ slides 08 | não | — |
| Linear SVM (`LinearSVC`) | 3 | ⚠️ TM08 usa `SVC` | curto | 🔎 Joachims (1998), SVM para texto |
| **Logistic regression com SGD** (`SGDClassifier`) | 3, modelo final | ❌ | **sim** | 🔎 Bottou (2010), *Large-scale machine learning with stochastic gradient descent*, COMPSTAT |
| `DummyClassifier` (baseline) | 3.1 | ❌, mas é trivial | não | — |
| Random Forest, Complement NB, MLP (testados e retirados) | 3 | ❌ | uma frase chega | 🔎 Rennie et al. (2003) para Complement NB |
| **Random search** | 3 | ❌ | **sim** | Bergstra & Bengio (2012), JMLR (já citado no texto, falta na lista) |
| **Pesos de classe** (`class_weight="balanced"`) | 5.1 | ⚠️ desequilíbrio só referido nos slides 03 | **sim** | 🔎 He & Garcia (2009), *Learning from imbalanced data*, IEEE TKDE |
| Macro F1 | 2 | ⚠️ TM06 (métricas) | não | 🔎 Sokolova & Lapalme (2009), Information Processing & Management |
| Bigramas | 5.6 | ✅ slides 03 | não | — |
| **N-gramas de caracteres** | 6.3 | ⚠️ slides 05 só no FastText | curto | Cavnar & Trenkle (1994), já no NB02 |
| Seleção de features com qui-quadrado | 6.4 | ✅ slides 03 | não | 🔎 Yang & Pedersen (1997), opcional |
| Juntar matrizes (`hstack`) de blocos TF-IDF | 6 | ❌ | não (é só código) | — |
| Validação cruzada estratificada | 7 | ✅ TM08 | não | — |
| **Previsões out-of-fold + offsets por classe** | 8 | ❌ | **sim** | 🔎 Lipton, Elkan & Narayanaswamy (2014), *Optimal thresholding of classifiers to maximize F1*, ECML PKDD |
| Manter stopwords (estilo) | 5.4 | — | não | Stamatatos (2009), já no NB01 |

**Para fazer:** criar no fim do NB03 uma secção **References** e uma **Annex: Techniques Not Covered in Class**, como no NB02, com SGD, random search, pesos de classe, offsets (+ out-of-fold) e, em poucas linhas, o Linear SVM e os n-gramas de caracteres.

---

## Notebook 4: Análise de sentimento (em curso)

**Não tem referências nem anexo.** O texto inicial ainda é uma cópia do NB02 (está marcado como TO DO).

| Técnica | Secção | Aulas | Anexo? | Referência |
|---|---|---|---|---|
| VADER | 3.1 | ✅ TM07 | não | Hutto & Gilbert (2014) |
| TextBlob | 3.3 | ✅ TM07 | não | sem artigo (software) |
| **NRC Emotion Lexicon** | 3.4 | ❌ (os "NRC" do TM07 eram falsos positivos) | **sim** | Mohammad & Turney (2013), Computational Intelligence |
| Correlação de Spearman | 4.1, 7 | ⚠️ | curto, ou nenhum se for considerado estatística básica | — |
| Transformer / RoBERTa (opcional) | 3.5 | ⚠️ slides 05 falam de BERT, mas não de sentimento | sim, se for feito | 🔎 Barbieri et al. (2020), TweetEval, Findings of EMNLP |
| Arco emocional (opcional) | 8.3 | ❌ | sim, se for feito | Reagan et al. (2016), EPJ Data Science |
| Hipóteses da literatura | intro | — | — | Napier & Shamir (2018); Brand et al. (2019); DeWall et al. (2011) |

---

## annex_dense_features.ipynb

- Ainda tem três **[TO FILL after the run]**. Como estas features não são usadas, preencher só com os números que o NB03 6.6 já dá, ou apagar as células de observações.
- A rima e o estilo vêm de Mayer et al. (2008) e as features de sentimento usam VADER. Basta citar as duas (já estão na lista do NB01).
- O nome "annex" pode confundir-se com o anexo teórico das guidelines. Vale a pena dizer na primeira célula que é código testado e não usado, e não um anexo teórico.

---

## Decisões a tomar

1. **Uma lista de referências por notebook ou uma lista global?** Sugiro uma por notebook, porque cada notebook é corrido e lido em separado. Usar o mesmo formato em todos (APA 7).
2. **Onde ficam os anexos?** O NB02 já tem a Secção 9. Sugiro fazer igual no NB03 e no NB04, cada um no fim do próprio notebook.
3. **Software e normas técnicas** (langdetect, Unicode, TextBlob): aceites como documentação ou retirados? Pergunta para o professor.
4. Escrever a introdução **no fim**: o Abstract e os "Expected results" dependem dos resultados do NB03 e do NB04.
