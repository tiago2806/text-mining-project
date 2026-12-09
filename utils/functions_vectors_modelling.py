# Data handling
import numpy as np
import pandas as pd
from scipy import sparse

# Machine learning
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC


def evaluate_models(X_train_vec, X_test_vec, y_train, y_test, representation_name):
    models = {
        'Naive Bayes': MultinomialNB(),
        'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
        'SGD Logistic Regression': SGDClassifier(
            class_weight='balanced',
            loss='log_loss',
            max_iter=1000,
            n_jobs=-1,
            random_state=42,
        ),
        'Linear SVM': LinearSVC(class_weight='balanced', random_state=42),
        # Models tested in a first exploratory run and left out (see Notebook 3, Section 3):
        # Random Forest: by far the slowest model and one of the lowest scores
        # 'Random Forest': RandomForestClassifier(class_weight='balanced', n_estimators=50, random_state=42),
        # Complement Naive Bayes: always below or equal to the Multinomial Naive Bayes
        # 'Complement Naive Bayes': ComplementNB(),
        # Neural network (one hidden layer): best with Bag-of-Words, but below the SGD with TF-IDF and much slower
        # 'MLP': MLPClassifier(hidden_layer_sizes=(128,), early_stopping=True, random_state=42),
    }

    results = []

    for name, model in models.items():
        # Naive Bayes needs non-negative features, so it is skipped for Word2Vec, Doc2Vec and GloVe
        if name == 'Naive Bayes':
            if sparse.issparse(X_train_vec):
                has_negative = (X_train_vec.data < 0).any()
            else:
                has_negative = (X_train_vec < 0).any()

            if has_negative:
                print(f"Skipping {name}: the features contain negative values.")
                continue

        print(f"Training {name} with {representation_name}...")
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
