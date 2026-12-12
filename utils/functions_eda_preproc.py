# Standard library
import re
import unicodedata

# Data handling
import numpy as np
import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect

# Text processing
import nltk

# Machine learning
from sklearn.feature_extraction.text import CountVectorizer

#defining the labels for the section tags
#the order matters, pre chorus has to come before chores
section_tag_labels = [
    ("pre chorus", "pre_chorus"), ("post chorus", "post_chorus"),
    ("ch(?:orus|rous|ours|orous)", "chorus"), ("verse|verso|couplet", "verse"),
    ("hook", "hook"), ("bridge", "bridge"), ("intro", "intro"), ("outro", "outro"),
    ("refrain", "refrain"), ("interlude", "interlude"), ("skit", "skit"),
    ("instrumental", "instrumental"), ("break", "breakdown"), ("drop|build", "drop"),
    ("solo", "solo"), ("spoken|talking", "spoken"),
]

#repetition marks like "[x2]" or "[Repeat]", they are not section so they need to be ignored
repetition_marks = {"x", "repeat", "times"} 


def normalize_section_tag(tag):
    """Turn the text inside one [...] tag into a list of labels.

    Example: "Verse 2: Snoop Dogg" -> ["verse", "artist_credit"]
    """
    tag = tag.lower().strip()

    if re.fullmatch(r"\?+", tag): # "[?]" -> words that could not be transcribed
        return ["unknown_lyric"]               

    # "verse 2: snoop dogg" -> section_tag "verse", artist_credit "snoop dogg"
    if ":" in tag:
        section_tag, artist_credit = tag.split(":", 1)
    else:
        #if there's no ":", the tag is the section and there´s no credit
        section_tag, artist_credit = tag, "" 

    # keep only letters ("verse 2" -> "verse")
    section_tag = re.sub(r"[^a-z]+", " ", section_tag).strip()
    artist_credit = re.sub(r"[^a-z]+", " ", artist_credit).strip()

    labels = []
    # add "artist_credit" if a name follows the ":" AND not only a repetition mark like "x2"
    if artist_credit != "" and not all(word in repetition_marks for word in artist_credit.split()):
        labels.append("artist_credit")         

    # no section or only a repetition mark ("[x2]")
    if section_tag == "" or all(word in repetition_marks for word in section_tag.split()):
        return labels                          

    section_tag = re.sub(r"\b(pre|post)(?=chorus|hook)", r"\1 ", section_tag)  # "prechorus" -> "pre chorus"
    for pattern, label in section_tag_labels:
        if re.search(rf"\b{pattern}", section_tag):  # \b -> "universe" is not read as "verse"
            return [label] + labels
    return ["other_tag"] + labels  # no pattern matched


# A line that is only a section label, without brackets: "Chorus:", "(Verse 2)", "Hook x2"
section_label_line = r"(?im)^[^\w\n]*((?:pre-?chorus|chorus|verse|hook|bridge|intro|outro|refrain)\b[ \t\d:()x.#-]*?)[ \t\r]*$"

def extract_section_tags(lyrics):
    """Return a space-separated string with the normalized [...] section tags of each lyric.

    Tags are kept in order of appearance (repetitions included). Notebook 3 vectorizes
    them with sublinear_tf, so a repeated tag adds little weight. Lyrics without tags get "".
    """
    lyrics = re.sub(section_label_line, r"[\1]", lyrics) 

    labels = []

    for tag in re.findall(r"\[([^\]\n]{1,80})\]", lyrics):
        labels += normalize_section_tag(tag)
    return " ".join(labels)


# Non-lyrical elements searched by extract_special_elements (also used in Notebook 2 to check them)
special_elements_patterns = {
    "url": r"https?://\S+|www\.\w\S*",          # not "www..." (a letter or digit after "www.")
    "email": r"\S+@\S+\.\w+",
    "mention": r"(?<!\S)@\w+",
    "hashtag": r"#[A-Za-z]\w*",               # a letter after "#": "#1" means "number one"
    "emoji": "[\u2600-\u27FF\U00010000-\U0001D3FF\U0001D800-\U0010FFFF]",
    "html_tag": r"</?[A-Za-z!][^>\n]{0,80}>",  # "<br>", "<!-- -->"; not "<2>" or "< hook >"
    "repeat_mark":  r"(?i)\(?(?<![\w.])(?:repeat\s*)?(?:x\s?\d{1,2}|\d{1,2}\s?x)(?!\w)\)?",        # "(x2)", "(Repeat 3X)": removed from the text by clean_text
}

def extract_special_elements(lyrics, prose_threshold=20):
    """Return a space-separated string with the non-lyrical elements found in each raw text.

    These are elements that clean_text removes (URLs, emojis, hashtags, mentions, HTML tags
    and repetition marks; e-mails only partly, through the mention pattern), plus two layout labels,
    also lost when newlines are removed: 'single_line' when the whole text is on one line,
    and 'prose' when a text with several lines has long lines (mean words per non-empty
    line above prose_threshold). Section tags are removed first, so "[Hook #2]" is not
    read as a hashtag. Each label appears at most once per text. Texts without any get "".
    """
    lyrics = re.sub(r"\[[^\]\n]{1,80}\]", " ", lyrics)

    labels = []
    for name, pattern in special_elements_patterns.items():
        if re.search(pattern, lyrics):
            labels.append(name)

    # layout: one line only, or long lines (prose)
    lines = [line for line in lyrics.split("\n") if line.strip() != ""]
    if len(lines) == 1:
        labels.append("single_line")
    elif len(lines) > 1 and len(lyrics.split()) / len(lines) > prose_threshold:
        labels.append("prose")

    return " ".join(labels)


def clean_text(texts, sentiment=False, keep_lines=False):
    """Clean a Series of raw lyrics.

    Default (classification): removes everything that is not a word of the song, including
    emojis, punctuation and line breaks. sentiment=True keeps the punctuation and the emojis,
    which VADER uses; keep_lines=True also keeps the line breaks.
    """
    #normalize apostrophes
    texts = texts.astype(str).str.replace(r"[\u2018\u2019\u02BC\uFF07\x91\x92`\u00B4\u2032]", "'", regex=True)
    #replace the cyrillic "e"
    texts = texts.str.replace(r"(?<=[A-Za-z])\u0435|\u0435(?=[A-Za-z])", "e", regex=True)
    #strip accents
    texts = texts.str.normalize("NFKD").str.replace(r"[\u0300-\u036f]", "", regex=True)

    texts = texts.str.replace(r"@\S+", " ", regex=True) # mentions
    texts = texts.str.replace(r"https?://\S+|www\.\w\S*", " ", regex=True) # urls
    texts = texts.str.replace(r"<.*?>", " ", regex=True) # html tags
    texts = texts.str.replace(r"\[.*?\]", " ", regex=True) # section tags
    texts = texts.str.replace(section_label_line, " ", regex=True)   # section labels without brackets
    texts = texts.str.replace(special_elements_patterns["repeat_mark"], " ", regex=True)  # (x2)
    texts = texts.str.replace("#", "") # #love -> love

    if sentiment == False:
        texts = texts.str.replace(special_elements_patterns["emoji"], " ", regex=True)
        texts = texts.str.replace(r"(?<=\d)/(?=\d)", "_", regex=True)  # 24/7 -> 24_7
        texts = texts.str.replace(r"[^a-zA-Z0-9'\s_]|(?<!\d)_|_(?!\d)", " ", regex=True)  # punctuation, except ' and 24_7

    if keep_lines == False:
        texts = texts.str.replace(r"\s+", " ", regex=True).str.strip()
    return texts


def detect_language(text):
    try:
        return detect(text[:3000])
    except LangDetectException:
        return "unknown"

##################################################################


lemmatizer = nltk.stem.WordNetLemmatizer()


def lemmatize_token(word, tag):
    """Lemmatize one word using its POS tag ("losing"/VBG -> "lose").

    Only verbs, nouns, adjectives and adverbs are lemmatized: other words (pronouns,
    prepositions...) would come out wrong ("us" -> "u", "his" -> "hi").
    Nouns ending in "ss" are also kept ("boss" would become "bos").
    """
    # First letter of the Penn Treebank tag -> WordNet category (J = adjective, V = verb, ...)
    pos = {"J": "a", "V": "v", "R": "r", "N": "n"}.get(tag[0])
    if pos is None or (pos == "n" and word.endswith("ss")):
        return word
    return lemmatizer.lemmatize(word, pos)


# Contractions and informal forms, written out in full
contractions_dict = {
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

# One regex with all the contractions (longest first, so "you'd've" is not cut at "you'd")
contraction_pattern = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(form) for form in sorted(contractions_dict, key=len, reverse=True)) + r")(?!\w)"
)


def remove_stopwords_from_text(text):
    """Remove NLTK's English stopwords from a normalized text."""
    stopwords = set(nltk.corpus.stopwords.words("english"))
    return " ".join(word for word in text.split() if word not in stopwords)


def normalize_text(text, lemmatize=True, tokenized_output=False):
    """Normalize a cleaned lyric: lowercase, expand contractions, tokenize and (optionally) lemmatize.

    Example: "I'm losing something" -> "i be lose something"
    """
    text = text.lower()
    text = contraction_pattern.sub(lambda match: contractions_dict[match.group(0)], text)  # "i'm" -> "i am"
    text = text.replace("'", "")    # leftover apostrophes ("lovin'" -> "lovin")
    tokens = nltk.word_tokenize(text)

    # POS tags are only needed to lemmatize (the slow step)
    if lemmatize:
        tokens = [lemmatize_token(word, tag) for word, tag in nltk.pos_tag(tokens)]

    if tokenized_output:
        return tokens
    return " ".join(tokens)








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
