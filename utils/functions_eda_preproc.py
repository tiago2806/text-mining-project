# Standard library
import re
import unicodedata

# Data handling
import numpy as np
import pandas as pd

# Text processing
import nltk

# Machine learning
from sklearn.feature_extraction.text import CountVectorizer


# Characters used as apostrophes in the lyrics: typographic quotes, modifier letter,
# fullwidth, Windows-1252 quotes (\x91, \x92), backtick, acute accent and prime.
APOSTROPHE_PATTERN = r"[\u2018\u2019\u02BC\uFF07\x91\x92`\u00B4\u2032]"

# Cyrillic letters that look identical to Latin ones. About 10% of the lyrics contain
# words like "th\u0435" or "lov\u0435" written with a Cyrillic "\u0435" (U+0435).
CYRILLIC_TO_LATIN = str.maketrans({
    "\u0430": "a", "\u0435": "e", "\u043E": "o", "\u0440": "p", "\u0441": "c", "\u0443": "y", "\u0445": "x",
    "\u0456": "i", "\u0455": "s", "\u0458": "j", "\u0501": "d", "\u04BB": "h",
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041A": "K", "\u041C": "M", "\u041D": "H", "\u041E": "O",
    "\u0420": "P", "\u0421": "C", "\u0422": "T", "\u0425": "X", "\u0406": "I", "\u0408": "J", "\u0405": "S",
})
_MIXED_SCRIPT_WORD = re.compile(r"\S*[\u0400-\u04FF]\S*")


def fix_homoglyphs(text):
    """Replace Cyrillic look-alike letters with Latin ones, only inside words that also
    contain Latin letters ("th\u0435" -> "the"). Words written fully in Cyrillic are kept."""

    def fix_word(match):
        word = match.group(0)
        return word.translate(CYRILLIC_TO_LATIN) if re.search(r"[A-Za-z]", word) else word

    return _MIXED_SCRIPT_WORD.sub(fix_word, text)


# Emojis and other symbols. The "mathematical" letters (U+1D400 to U+1D7FF, e.g. "𝘦") are left out:
# they are styled letters, not emojis, and the accent step turns them into normal letters.
EMOJI_PATTERN = "[☀-⟿\U00010000-\U0001D3FF\U0001D800-\U0010FFFF]"

# Repetition marks written in the lyric text: "(x2)", "x4", "2x", "(Repeat 3X)".
# The digits must stand alone, so "2x4" or "x10y" are not matched.
REPEAT_MARK_PATTERN = r"(?i)\(?(?<![\w.])(?:repeat\s*)?(?:x\s?\d{1,2}|\d{1,2}\s?x)(?!\w)\)?"


def clean_text(texts, sentiment=False, keep_lines=False):
    """Clean a Series of raw lyrics.

    Default (classification): removes everything that is not a word of the song, including
    emojis, punctuation and line breaks. sentiment=True keeps the punctuation and the emojis,
    which VADER uses; keep_lines=True also keeps the line breaks.
    """
    texts = texts.astype(str).str.replace(APOSTROPHE_PATTERN, "'", regex=True)
    # Must run before the punctuation step, which would turn "thе" into "th"
    texts = texts.apply(fix_homoglyphs)
    # Strip accents ("café" -> "cafe") so the punctuation step does not split words in two
    texts = texts.apply(lambda x: "".join(ch for ch in unicodedata.normalize("NFKD", x)
                                          if not unicodedata.combining(ch)))
    if not sentiment:
        texts = texts.str.replace(EMOJI_PATTERN, " ", regex=True)
    texts = texts.str.replace("#", "", regex=False)  # hashtags: the word after "#" is kept

    # Mentions, URLs, HTML tags, section tags and repetition marks (saved before in other columns)
    for pattern in [r"@\S+", r"https?://\S+|www\.\w\S*", r"<.*?>", r"\[.*?\]", REPEAT_MARK_PATTERN]:
        texts = texts.str.replace(pattern, " ", regex=True)

    if not keep_lines:
        texts = texts.str.replace(r"[\n\t\r]+", " ", regex=True)
    if not sentiment:
        # Numbers joined by a slash (24/7, 9/11) are kept as one token ("24_7")
        texts = texts.str.replace(r"(?<=\d)/(?=\d)", "_", regex=True)
        # Every symbol except apostrophes, and every underscore that is not between two digits
        texts = texts.str.replace(r"[^a-zA-Z0-9'\s_]|(?<!\d)_|_(?!\d)", " ", regex=True)
    if not keep_lines:
        texts = texts.str.replace(r"\s+", " ", regex=True).str.strip()
    return texts


wordnet_lem = nltk.stem.WordNetLemmatizer()

def get_wordnet_pos(tag):
    """WordNet category of a Penn Treebank tag, or None for the closed classes
    (pronouns, prepositions, determiners...), which WordNet does not cover."""
    if tag.startswith('J'):
        return 'a'
    elif tag.startswith('V'):
        return 'v'
    elif tag.startswith('R'):
        return 'r'
    elif tag.startswith('N'):
        return 'n'
    return None


def lemmatize_token(word, tag):
    """Lemmatize one word with its POS tag.
    Words without a WordNet category are kept as they are: sending them to the noun
    lemmatizer gave wrong forms ("us" -> "u", "his" -> "hi", "as" -> "a").
    Nouns ending in "ss" are also kept, because WordNet strips their final "s"
    ("boss" -> "bos", "kiss" -> "kis")."""
    pos = get_wordnet_pos(tag)
    if pos is None or (pos == 'n' and word.endswith('ss')):
        return word
    return wordnet_lem.lemmatize(word, pos)


CONTRACTIONS = {
    "ain't": "is not", "aren't": "are not", "can't": "cannot",
    "could've": "could have", "couldn't": "could not", "didn't": "did not",
    "doesn't": "does not", "don't": "do not", "hadn't": "had not",
    "hasn't": "has not", "haven't": "have not", "isn't": "is not",
    "mustn't": "must not", "shan't": "shall not", "shouldn't": "should not",
    "wasn't": "was not", "weren't": "were not", "won't": "will not",
    "would've": "would have", "wouldn't": "would not", "wanna":"want to", "gonna": "going to",
    "i'm": "i am", "i've": "i have", "i'll": "i will", "i'd": "i would",
    "you're": "you are", "you've": "you have", "you'll": "you will", "you'd": "you would",
    "we're": "we are", "we've": "we have", "we'll": "we will", "we'd": "we would",
    "they're": "they are", "they've": "they have", "they'll": "they will", "they'd": "they would",
    "he's": "he is", "he'll": "he will", "he'd": "he would",
    "she's": "she is", "she'll": "she will", "she'd": "she would",
    "it's": "it is", "it'll": "it will", "it'd": "it would",
    "that's": "that is", "there's": "there is", "here's": "here is",
    "what's": "what is", "who's": "who is", "let's": "let us",
}
# Compiled once (it used to be rebuilt for every lyric); longest forms first.
CONTRACTION_PATTERN = re.compile(
    r"(?<!\w)(?:" + "|".join(
        re.escape(form) for form in sorted(CONTRACTIONS, key=len, reverse=True)
    ) + r")(?!\w)"
)

_nltk_stopwords = None

def nltk_stopwords():
    """NLTK English stopwords as a set, loaded once (after the notebook downloads them)."""
    global _nltk_stopwords
    if _nltk_stopwords is None:
        _nltk_stopwords = set(nltk.corpus.stopwords.words("english"))
    return _nltk_stopwords


def remove_stopwords_from_text(text, custom_stopwords=None):
    """Remove the NLTK stopwords (and optional custom ones) from an already normalized,
    space-separated text. Used to build lyrics_normalized from the lemmatized lyrics
    without running the POS tagger a second time."""
    stop = nltk_stopwords() | set(custom_stopwords or [])
    return " ".join(word for word in str(text).split() if word not in stop)


def normalize_text(text, normalize_contractions=True, lowercase=True, remove_stopwords=True,
                   custom_stopwords=None, lemmatize=True, tokenized_output=False):
    """Classification pipeline of Section 5: lowercase, expand contractions, tokenize,
    POS-tag, lemmatize and (optionally) remove stopwords. Each step can be switched off,
    which is how the example table of Section 5.1 shows one step at a time."""
    text = str(text)

    # Convert curly apostrophes even when normalize_text is called on raw text.
    text = re.sub(APOSTROPHE_PATTERN, "'", text)

    if lowercase:
        text = text.lower()

    if normalize_contractions:
        text = CONTRACTION_PATTERN.sub(lambda match: CONTRACTIONS[match.group(0)], text)

    # Strip remaining quote/possessive apostrophes after expanding contractions,
    # so tokenizers cannot emit an apostrophe as a standalone "word".
    text = text.replace("'", "")

    tokenized_text = nltk.tokenize.word_tokenize(text)
    tokenized_text = [token for token in tokenized_text if re.search(r"[A-Za-z0-9]", token)]

    # 1. POS tagging on the full sentence context (before removing stopwords)
    tagged_tokens = nltk.pos_tag(tokenized_text)

    # 2. First stopword pass
    all_stopwords = set()
    if remove_stopwords:
        all_stopwords = nltk_stopwords() | set(custom_stopwords or [])
        tagged_tokens = [(w, t) for w, t in tagged_tokens if w not in all_stopwords]

    # 3. Lemmatization guided by the POS tag
    if lemmatize:
        tokenized_text = [lemmatize_token(w, t) for w, t in tagged_tokens]
    else:
        tokenized_text = [w for w, _ in tagged_tokens]

    if remove_stopwords:
        tokenized_text = [token for token in tokenized_text if token not in all_stopwords]

    if tokenized_output:
        return tokenized_text
    else:
        return " ".join(tokenized_text)
    

# Ordered so that the more specific labels are matched first ("pre-chorus" before "chorus").
# Each pattern is a regex that must start a word: it also covers common typos ("chrous"),
# Spanish and French names of a verse ("verso", "couplet") and electronic music sections.
SECTION_TAG_LABELS = [
    ("pre chorus", "pre_chorus"), ("post chorus", "post_chorus"),
    ("ch(?:orus|rous|ours|orous)", "chorus"), ("verse|verso|couplet", "verse"),
    ("hook", "hook"), ("bridge", "bridge"), ("intro", "intro"), ("outro", "outro"),
    ("refrain", "refrain"), ("interlude", "interlude"), ("skit", "skit"),
    ("instrumental", "instrumental"), ("break", "breakdown"), ("drop|build", "drop"),
    ("solo", "solo"), ("spoken|talking", "spoken"),
]

# Repetition marks such as "[x2]", "[2x]" or "[Repeat]": they are not sections, so they are ignored.
REPEAT_MARK = re.compile(r"(?:x|repeat|times)(?: (?:x|repeat|times))*")


def letters_only(text):
    """Lowercase letters and single spaces only ("Verse 2" -> "verse")."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", text.lower())).strip()


def normalize_section_tag(tag):
    """Map the text inside one [...] tag to a list of normalized labels.

    Example: "Verse 2: Snoop Dogg" -> ["verse", "artist_credit"]
    """
    tag = tag.lower().strip()
    if re.fullmatch(r"\?+", tag):
        return ["unknown_lyric"]       # "[?]": lyrics that could not be transcribed
    if not re.search(r"[a-z]", tag):
        return []                      # e.g. "[...]" or "[2]" without letters

    labels = []
    credit = letters_only(tag.split(":", 1)[1]) if ":" in tag else ""
    if credit and not REPEAT_MARK.fullmatch(credit):
        labels.append("artist_credit")  # section credited to a named artist

    section = letters_only(tag.split(":", 1)[0])
    if not section or REPEAT_MARK.fullmatch(section):
        return labels
    section = re.sub(r"\b(pre|post)(?=chorus|hook)", r"\1 ", section)  # "prechorus" -> "pre chorus"
    for pattern, label in SECTION_TAG_LABELS:
        # \b: the label must start a word, so "universe" or "reverse" are not read as "verse"
        if re.search(rf"\b{pattern}", section):
            return [label] + labels
    return ["other_tag"] + labels


def extract_section_tags(dataset, column):
    """Return a space-separated string with the normalized [...] section tags of each lyric.

    Tags are kept in order of appearance (repetitions included). Notebook 3 vectorizes
    them with sublinear_tf, so a repeated tag adds little weight. Lyrics without tags get "".
    """
    tag_pattern = re.compile(r"\[([^\]\n]{1,80})\]")

    def tags_of(text):
        labels = []
        for tag in tag_pattern.findall(str(text)):
            labels.extend(normalize_section_tag(tag))
        return " ".join(labels)

    return dataset[column].astype(str).apply(tags_of)


# Non-lyrical elements searched by extract_special_elements (also used in Notebook 2 to check them)
SPECIAL_ELEMENT_PATTERNS = {
    "url": r"https?://\S+|www\.\w\S*",          # not "www..." (a letter or digit after "www.")
    "email": r"\S+@\S+\.\w+",
    "mention": r"(?<!\S)@\w+",
    "hashtag": r"#[A-Za-z]\w*",               # a letter after "#": "#1" means "number one"
    "emoji": EMOJI_PATTERN,
    "html_tag": r"</?[A-Za-z!][^>\n]{0,80}>",  # "<br>", "<!-- -->"; not "<2>" or "< hook >"
    "repeat_mark": REPEAT_MARK_PATTERN,        # "(x2)", "(Repeat 3X)": removed from the text by clean_text
}


def extract_special_elements(dataset, column, prose_threshold=20):
    """Return a space-separated string with the non-lyrical elements found in each raw text.

    These are elements that clean_text removes (URLs, emojis, hashtags, mentions, HTML tags
    and repetition marks; e-mails only partly, through the mention pattern), plus two layout labels,
    also lost when newlines are removed: 'single_line' when the whole text is on one line,
    and 'prose' when a text with several lines has long lines (mean words per non-empty
    line above prose_threshold). Section tags are removed first, so "[Hook #2]" is not
    read as a hashtag. Each label appears at most once per text. Texts without any get "".
    """
    patterns = {name: re.compile(pattern) for name, pattern in SPECIAL_ELEMENT_PATTERNS.items()}
    section_tag = re.compile(r"\[[^\]\n]{1,80}\]")

    def elements_of(text):
        text = section_tag.sub(" ", str(text))
        labels = [name for name, pattern in patterns.items() if pattern.search(text)]

        lines = [line for line in text.split("\n") if line.strip()]
        if len(lines) == 1:
            labels.append("single_line")
        elif lines and sum(len(line.split()) for line in lines) / len(lines) > prose_threshold:
            labels.append("prose")
        return " ".join(labels)

    return dataset[column].astype(str).apply(elements_of)


def vocabulary_summary(dataset, columns):
    """Size of the vocabulary and number of words per song of each text version (Section 6.1).
    Words are the space-separated tokens; lyrics_cleaned is lowercased first, so that only the
    other steps (contractions, lemmatization, stopwords) are compared with it."""
    rows = {}
    for column in columns:
        words = dataset[column].str.lower().str.split()
        words_per_song = words.str.len()
        rows[column] = {
            "Distinct words": words.explode().nunique(),
            "Mean words per song": words_per_song.mean(),
            "Median words per song": words_per_song.median(),
        }
    return pd.DataFrame(rows).T


def term_share_by_genre(texts, labels, ngram=1, min_songs=20, stopwords=None):
    """Percentage of the songs of each genre that contain each term (word or bigram) at least once.

    Only counts: CountVectorizer(binary=True) marks, for each song, which terms it contains.
    Terms found in fewer than min_songs songs are left out. With ngram=2 and a stopword set,
    the bigrams made only of stopwords (e.g. "of the") are also left out.
    Returns a DataFrame with one row per term and one column per genre."""
    counter = CountVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(ngram, ngram),
                              min_df=min_songs, binary=True)
    presence = counter.fit_transform(texts)
    terms = counter.get_feature_names_out()
    labels = np.asarray(labels)
    share = pd.DataFrame({
        genre: np.asarray(presence[labels == genre].mean(axis=0)).ravel() * 100
        for genre in pd.unique(labels)
    }, index=terms)
    if stopwords is not None:
        share = share[[not all(word in stopwords for word in term.split()) for term in share.index]]
    return share


def most_frequent_terms(share, genres, top_n=10):
    """Table with the top_n terms of each genre, ranked by the % of its songs that contain them."""
    return pd.DataFrame({
        genre: [f"{term} ({value:.0f}%)" for term, value in share[genre].nlargest(top_n).items()]
        for genre in genres
    }, index=range(1, top_n + 1)).rename_axis("Rank")


def overrepresented_terms(share, labels, genres, top_n=10, min_share=3):
    """Terms that are much more common in one genre than in the others (Section 6.2).

    For each genre, takes the terms present in at least min_share % of its songs and ranks them
    by the ratio between that % and the % of songs of all the other genres that contain them.
    Returns {genre: DataFrame with the two percentages of the top_n terms}."""
    genre_sizes = pd.Series(labels).value_counts()
    result = {}
    for genre in genres:
        others = [g for g in share.columns if g != genre]
        share_others = (share[others] * genre_sizes[others]).sum(axis=1) / genre_sizes[others].sum()
        candidates = share.index[share[genre] >= min_share]
        ratio = share.loc[candidates, genre] / share_others[candidates].clip(lower=0.1)
        top = ratio.nlargest(top_n).index
        result[genre] = pd.DataFrame({"This genre": share.loc[top, genre],
                                      "Other genres": share_others[top]})
    return result


def word_song_counts(texts):
    """Number of songs that contain each word, and number of times each word appears in total."""
    words = texts.str.split()
    songs_per_word = words.apply(set).explode().value_counts()
    occurrences_per_word = words.explode().value_counts()
    return songs_per_word, occurrences_per_word.loc[songs_per_word.index]
