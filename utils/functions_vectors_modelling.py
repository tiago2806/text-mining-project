import numpy as np
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
import pandas as pd
from scipy import sparse
from collections import Counter

from tqdm.auto import tqdm


def evaluate_models(X_train_vec, X_test_vec, y_train, y_test, representation_name):
    models = {
        'Naive Bayes': MultinomialNB(),
        'Complement Naive Bayes': ComplementNB(),
        'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state= 42),
        'SGD Logistic Regression': SGDClassifier(
            class_weight='balanced',
            loss='log_loss',
            max_iter=1000,
            random_state=42,
        ),
        'Linear SVM': LinearSVC(class_weight='balanced', random_state=42),
        
        'Neural Network (MLP)': MLPClassifier(hidden_layer_sizes=(128,),activation='relu',solver='adam',
            alpha=1e-4,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=100,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=5,
            random_state=42,
        ),
        'Random Forest': RandomForestClassifier(class_weight='balanced', n_estimators=50, random_state=42)
    }
    
    results = []
    
    for name, model in models.items():
        if name == 'Neural Network (MLP)' and not sparse.issparse(X_train_vec):
            print(f"Skipping {name}: this baseline only uses it with sparse matrices.")
            continue

        # Naive Bayes models need non-negative features, so they are skipped for Word2Vec / GloVe
        if name in ('Naive Bayes', 'Complement Naive Bayes'):

            if sparse.issparse(X_train_vec):
                has_negative = (X_train_vec.data < 0).any()
            else:
                has_negative = (X_train_vec < 0).any()

            if has_negative:
                print(f"Skipping {name}: the features contain negative values.")
                continue
            
            
        print(f"Training {name} with {representation_name}...")
        if name == 'Neural Network (MLP)':
            label_encoder = LabelEncoder()
            y_train_encoded = label_encoder.fit_transform(pd.Series(y_train).astype(str))
            model.fit(X_train_vec, y_train_encoded)
            preds_encoded = model.predict(X_test_vec)
            preds = label_encoder.inverse_transform(preds_encoded)
        else:
            model.fit(X_train_vec, y_train)
            preds = model.predict(X_test_vec)
        score = f1_score(y_test, preds, average='macro')
        
        results.append({
            'Representation': representation_name,
            'Model': name,
            'Macro F1-Score': round(score, 4)
        })
        
    return pd.DataFrame(results).sort_values(by='Macro F1-Score', ascending=False)

def document_vector(word2vec_model, doc):
    """
    Takes a song (list of words) and a word embedding model.
    Returns the mean of the word vectors. Words missing from the vocabulary are ignored.
    """
    # Keep only the words that exist in the model vocabulary
    words_in_vocab = [word for word in doc if word in word2vec_model.key_to_index]
    
    if not words_in_vocab:
        # Empty song or no known words: return a zero vector
        return np.zeros(word2vec_model.vector_size)
    
    # Average the vectors of those words
    return np.mean(word2vec_model[words_in_vocab], axis=0)

def create_cooccurrence_matrix(texts, max_vocab_size: int = 520, window_size: int = 8):
    
    lyrics = pd.Series(texts).fillna("").astype(str)

    word_counts = Counter(
        word
        for lyric in lyrics
        for word in lyric.split()
    )
    cooccurrence_vocab = [word for word, _ in word_counts.most_common(max_vocab_size)]
    word_to_id = {word: index for index, word in enumerate(cooccurrence_vocab)}

    vocab_len = len(cooccurrence_vocab)
    cooccurrence_matrix = np.zeros((vocab_len, vocab_len), dtype=np.float64)

    for lyric in tqdm(lyrics, desc="Counting global word co-occurrences"):
        tokens = lyric.split()
        for position, word in enumerate(tokens):
            word_id = word_to_id.get(word)
            if word_id is None:
                continue

            end = min(position + window_size + 1, len(tokens))
            for context_word in tokens[position + 1:end]:
                context_id = word_to_id.get(context_word)
                if context_id is not None and context_id != word_id:
                    cooccurrence_matrix[word_id, context_id] += 1
                    cooccurrence_matrix[context_id, word_id] += 1

    cooccurrence_df = pd.DataFrame(
        cooccurrence_matrix,
        index=cooccurrence_vocab,
        columns=cooccurrence_vocab,
    )

  
    print(f"Matrix shape: {cooccurrence_matrix.shape}")
    print(f"Vocabulary size: {vocab_len}")

    return cooccurrence_matrix, cooccurrence_df, cooccurrence_vocab, word_to_id



def average_glove_vectors(texts, glove_lookup):
    glove_vector_size = len(next(iter(glove_lookup.values())))
    document_vectors = []

    for text in pd.Series(texts).fillna("").astype(str):
        vectors = [glove_lookup[token] for token in text.split() if token in glove_lookup]
        if vectors:
            document_vectors.append(np.mean(vectors, axis=0))
        else:
            document_vectors.append(np.zeros(glove_vector_size))

    return np.vstack(document_vectors)