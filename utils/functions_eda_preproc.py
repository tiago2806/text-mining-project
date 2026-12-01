import re
import unicodedata
import nltk
from langdetect import detect, LangDetectException

def verify_language(dataset, column):

    non_english_idx = []
    for idx, row in dataset[column].items():
        try:
            if detect(row) != 'en':
                non_english_idx.append(idx)
        except Exception as e:
            print(f"Error detecting language for text: {row}. Error: {e}")

    if len(non_english_idx) == 0:
        print('All texts are in English.')
    else:
        print(f'Found {len(non_english_idx)} non-English texts, which represent {len(non_english_idx)/len(dataset)*100:.2f}% of the dataset.')
        print('Non-English texts:')
        print(dataset.loc[non_english_idx[:5], column])
        print('Dropping non-English texts from the dataset...')
        dataset.drop(index=non_english_idx, inplace=True)




def clean_text(dataset,column, emojis = True, hashtags = True, mentions = True,
                  urls = True, html_tags = True, square_brackets = True, newlines = True,
                  whitespaces = True, apostrophes=False, punctuation=True, accents=True):

    cleaned_col = dataset[column].astype(str).copy() 

    # Normalize typographic apostrophes before later contraction expansion.
    cleaned_col = cleaned_col.str.replace(r"[\u2018\u2019\u02BC\uFF07]", "'", regex=True)
    
    if accents:
        # Strip accents ("café" -> "cafe") so the punctuation step does not split words in two.
        cleaned_col = cleaned_col.apply(
            lambda x: "".join(ch for ch in unicodedata.normalize("NFKD", x) if not unicodedata.combining(ch)))
    
    if emojis:
        cleaned_col = cleaned_col.apply(
            lambda x: re.sub('[\u2600-\u27FF]|[\U00010000-\U0010ffff]',' ', x))
    
    if hashtags:
        cleaned_col = cleaned_col.apply(
            lambda x: re.sub(r'#', '', x))
            
    if mentions:
        cleaned_col = cleaned_col.apply(
            lambda x: re.sub(r'@\S+', ' ', x))
            
    if urls:
        cleaned_col = cleaned_col.apply(
            lambda x: re.sub(r'https?://\S+|www\.\S+',' ', x))
            
    if html_tags:
        cleaned_col = cleaned_col.apply(
            lambda x: re.sub(r'<.*?>',' ', x))

    if square_brackets:
        cleaned_col = cleaned_col.apply(
            lambda x: re.sub(r'\[.*?\]', ' ', x))
            
    if newlines:
        cleaned_col = cleaned_col.apply(
            lambda x: re.sub(r'[\n\t\r]+', ' ', x))
        
    if apostrophes:
        cleaned_col = cleaned_col.apply(
            lambda x: re.sub(r"[']", '', x))
               
    if punctuation:
        cleaned_col = cleaned_col.apply(
            lambda x: re.sub(r"[^a-zA-Z0-9'\s]", ' ', x))
            
    if whitespaces:
        cleaned_col = cleaned_col.apply(
            lambda x: re.sub(r'\s+', ' ', x).strip())

    return cleaned_col


def lemmatize_function(token):
    """Lemmatize one token with WordNet as a noun."""

    return nltk.stem.WordNetLemmatizer().lemmatize(token, "n")

wordnet_lem = nltk.stem.WordNetLemmatizer()

def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return 'a'
    elif tag.startswith('V'):
        return 'v'
    elif tag.startswith('R'):
        return 'r'
    return 'n'


def normalize_text(text,print_output = False, normalize_contractions = True,
                   lowercase = True, remove_stopwords = True,
                   custom_stopwords = None, lemmatize = True, stem = False,
                   list_pos = ["n","v","a","r","s"], tokenized_output = False):

    text = str(text)

    # Convert curly apostrophes even when normalize_text is called on raw text.
    text = re.sub(r"[\u2018\u2019\u02BC\uFF07]", "'", text)

    if lowercase:
        text = text.lower()

    if normalize_contractions:
        contractions = {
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
        contraction_pattern = re.compile(
            r"(?<!\w)(?:" + "|".join(
                re.escape(form) for form in sorted(contractions, key=len, reverse=True)
            ) + r")(?!\w)"
        )
        text = contraction_pattern.sub(lambda match: contractions[match.group(0)], text)

    # Strip remaining quote/possessive apostrophes after expanding contractions,
    # so tokenizers cannot emit an apostrophe as a standalone "word".
    text = text.replace("'", "")

    if custom_stopwords is None:
            custom_stopwords = set()
    else:
            custom_stopwords = set(custom_stopwords)

    tokenized_text = nltk.tokenize.word_tokenize(text)
    tokenized_text = [token for token in tokenized_text if re.search(r"[A-Za-z0-9]", token)]

    # 1. POS tagging on the full sentence context (before removing stopwords)
    tagged_tokens = nltk.pos_tag(tokenized_text)

    # 2. First stopword pass
    all_stopwords = set()
    if remove_stopwords:
        all_stopwords = set(nltk.corpus.stopwords.words("english"))
        if custom_stopwords:
            all_stopwords.update(custom_stopwords)
        tagged_tokens = [(w, t) for w, t in tagged_tokens if w not in all_stopwords]

    # 3. Lemmatization guided by the POS tag
    if lemmatize:
        tokenized_text = [wordnet_lem.lemmatize(w, get_wordnet_pos(t)) for w, t in tagged_tokens]
    else:
        tokenized_text = [w for w, _ in tagged_tokens]

    if remove_stopwords:
        tokenized_text = [token for token in tokenized_text if token not in all_stopwords]

    if stem:
        porterstemmer = nltk.stem.PorterStemmer()
        tokenized_text = [porterstemmer.stem(token) for token in tokenized_text]

    if print_output:
        print('Final normalized text:', tokenized_text)

    if tokenized_output:
        return tokenized_text
    else:
        return " ".join(tokenized_text)
    

# Ordered so that the more specific labels are matched first ("pre-chorus" before "chorus").
SECTION_TAG_LABELS = [
    ("pre chorus", "pre_chorus"), ("post chorus", "post_chorus"), ("chorus", "chorus"),
    ("verse", "verse"), ("hook", "hook"), ("bridge", "bridge"), ("intro", "intro"),
    ("outro", "outro"), ("refrain", "refrain"), ("interlude", "interlude"),
    ("skit", "skit"), ("breakdown", "breakdown"), ("instrumental", "instrumental"),
]


def normalize_section_tag(tag):
    """Map the text inside one [...] tag to a list of normalized labels.

    Example: "Verse 2: Snoop Dogg" -> ["verse", "artist_credit"]
    """
    tag = tag.lower().strip()
    if not re.search(r"[a-z]", tag):
        return []                      # e.g. "[?]" or "[2x]" without letters

    labels = []
    if ":" in tag and tag.split(":", 1)[1].strip():
        labels.append("artist_credit")  # section credited to a named artist

    section = re.sub(r"[^a-z ]", " ", tag.split(":", 1)[0])
    section = re.sub(r"\s+", " ", section).strip()
    for pattern, label in SECTION_TAG_LABELS:
        if pattern in section:
            return [label] + labels
    return ["other_tag"] + labels


def extract_section_tags(dataset, column):
    """Return a space-separated string with the normalized [...] section tags of each lyric.

    Tags are kept in order of appearance (repetitions included), so the column can be
    used both for counts and as input to a CountVectorizer. Lyrics without tags get "".
    """
    tag_pattern = re.compile(r"\[([^\]\n]{1,80})\]")

    def tags_of(text):
        labels = []
        for tag in tag_pattern.findall(str(text)):
            labels.extend(normalize_section_tag(tag))
        return " ".join(labels)

    return dataset[column].astype(str).apply(tags_of)

