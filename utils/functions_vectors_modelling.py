# Standard library
import os

# Data handling
import numpy as np
import pandas as pd

# Machine learning
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterSampler
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC


from scipy.sparse import hstack
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, chi2


def save_results(results, representation_name, path):
    """Saves the results of a representation in a CSV, replacing its old rows."""
    if os.path.exists(path):
        saved = pd.read_csv(path)
        other_rows = saved[saved["Representation"] != representation_name]  # drop the old rows of this one
        results = pd.concat([other_rows, results])
    results.to_csv(path, index=False)

def run_on_all_versions(representation_name, build_features, version_texts, y_train, y_val, path):
    """Tests a representation with the baseline models on every lyrics version and saves the scores."""
    all_scores = []
    for version, (train_text, val_text) in version_texts.items():
        print(f"Lyrics version: {version}")
        X_train, X_val = build_features(train_text, val_text)
        scores = evaluate_models(X_train, X_val, y_train, y_val, representation_name)
        scores['Lyrics version'] = version
        all_scores.append(scores)
    save_results(pd.concat(all_scores), representation_name, path)


def best_version_of(representation_name, path):
    """Lyrics version with the best grid score."""
    results = pd.read_csv(path)
    results = results[results["Representation"] == representation_name]
    return results.sort_values("Macro F1-Score", ascending=False)["Lyrics version"].iloc[0]

def show_grid(representation_name, path):
    """One row per model, one column per lyrics version."""
    results = pd.read_csv(path)
    results = results[results["Representation"] == representation_name]
    return results.pivot(index="Model", columns="Lyrics version", values="Macro F1-Score")

def random_search(representation_name, build_features, texts, y_train, y_val,
                  model_spaces, vectorizer_space, path, n_iter=60):
    """Tries n_iter random combinations of vectorizer and model parameters.
    Each one is trained on the training songs and scored on the validation songs."""
    train_text, val_text = texts
    search_space = [model_space | vectorizer_space for model_space in model_spaces]
    rows = []
    last_vectorizer_params = None
    for params in ParameterSampler(search_space, n_iter=n_iter, random_state=42):
        model_name = params.pop("model")
        vectorizer_params = {key: params.pop(key) for key in vectorizer_space}
        model_params = {key: float(value) for key, value in params.items()}  # what is left: alpha or C

        # The matrices are only built again when the vectorizer parameters change
        # (the embeddings have no vectorizer parameters, so they are built only once)
        if vectorizer_params != last_vectorizer_params:
            X_train, X_val = build_features(train_text, val_text, **vectorizer_params)
            last_vectorizer_params = vectorizer_params

        model = make_model(model_name, model_params).fit(X_train, y_train)
        val_f1 = round(f1_score(y_val, model.predict(X_val), average="macro"), 4)
        train_f1 = round(f1_score(y_train, model.predict(X_train), average="macro"), 4)
        print(f"{model_name} {vectorizer_params} {model_params}: val {val_f1}, train {train_f1}")
        rows.append({"Representation": representation_name, "Model": model_name, **vectorizer_params, **model_params,
                     "Macro F1-Score": val_f1, "Train F1": train_f1, "Overfitting": round(train_f1 - val_f1, 4)})

    save_results(pd.DataFrame(rows), representation_name, path)


def show_search(representation_name, path, top=5):
    """The best `top` candidates of the random search."""
    results = pd.read_csv(path)
    results = results[results["Representation"] == representation_name]
    return results.sort_values("Macro F1-Score", ascending=False).head(top)



def evaluate_models(X_train, X_val, y_train, y_val, representation_name):
    """Trains the baseline models on the training songs and scores them on both subsets (Macro F1)."""
    models = {
        'Naive Bayes': MultinomialNB(),
        'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
        'SGD Logistic Regression': SGDClassifier(class_weight='balanced', loss='log_loss', max_iter=1000,
                                                 n_jobs=-1, random_state=42),
        'Linear SVM': LinearSVC(class_weight='balanced', random_state=42)}

    results = []
    for name, model in models.items():
        # Naive Bayes needs non-negative features, so it is skipped for Word2Vec, Doc2Vec and GloVe
        if name == 'Naive Bayes' and X_train.min() < 0:
            print(f"Skipping {name}: the features contain negative values.")
            continue

        print(f"Training {name} with {representation_name}...")
        model.fit(X_train, y_train)
        val_f1 = f1_score(y_val, model.predict(X_val), average='macro')
        train_f1 = f1_score(y_train, model.predict(X_train), average='macro')
        results.append({
            'Representation': representation_name,
            'Model': name,
            'Macro F1-Score': round(val_f1, 4),
            'Train F1': round(train_f1, 4),
            'Overfitting': round(train_f1 - val_f1, 4),
        })

    return pd.DataFrame(results)


def make_model(name, params):
    """Builds one of the baseline models with the given parameters (used by random_search)."""
    if name == "Naive Bayes":
        return MultinomialNB(**params)
    if name == "Logistic Regression":
        return LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42, **params)
    if name == "SGD Logistic Regression":
        return SGDClassifier(loss="log_loss", class_weight="balanced", max_iter=1000, n_jobs=-1, random_state=42,
                             **params)
    if name == "Linear SVM":
        return LinearSVC(class_weight="balanced", random_state=42, **params)



#########################################################################3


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


##########################################################################33

def song_frame(songs, lyrics_column):
    """The text columns read by the model, for the given songs."""
    return pd.DataFrame({
        "lyrics": songs[lyrics_column],
        "title": songs["title"],
        "section_tags": songs["section_tags"],
        "special_elements": songs["special_elements"],
        "has_features": songs["has_features"].map({1: "has_features", 0: ""}),  # one 0/1 column
    })


def fit_features(blocks, fit_frame, apply_frame, y, select_k=None):
    """docstring"""
    fit_parts, apply_parts = [], []
    for vectorizer, column in blocks.values():
        vectorizer = clone(vectorizer)  # a fresh copy, so the same block can be fitted again later
        fit_parts.append(vectorizer.fit_transform(fit_frame[column]))
        apply_parts.append(vectorizer.transform(apply_frame[column]))
    X_fit = hstack(fit_parts).tocsr()       # the blocks side by side
    X_apply = hstack(apply_parts).tocsr()
    if select_k:
        selector = SelectKBest(chi2, k=select_k).fit(X_fit, y.loc[fit_frame.index])
        X_fit = selector.transform(X_fit)
        X_apply = selector.transform(X_apply)
    return X_fit, X_apply


def truncate_text(text, max_words):
    """Keep only the first max_words words of a text."""
    return " ".join(text.split()[:max_words])


def score_versions(blocks, frames, y_train, y_val, model, max_words=None, select_k=None):
    """Validation Macro F1, validation predictions and training Macro F1 of `model` on every lyrics version.
    frames: {version: (training frame, validation frame)}; max_words: {version: maximum number of words}."""
    scores, preds, train_scores = {}, {}, {}
    for version, (train_frame, val_frame) in frames.items():
        if max_words:
            train_frame = train_frame.assign(lyrics=train_frame["lyrics"].apply(truncate_text, max_words=max_words[version]))
            val_frame = val_frame.assign(lyrics=val_frame["lyrics"].apply(truncate_text, max_words=max_words[version]))
        X_train, X_val = fit_features(blocks, train_frame, val_frame, y_train, select_k=select_k)
        fitted_model = clone(model).fit(X_train, y_train)
        preds[version] = fitted_model.predict(X_val)
        scores[version] = round(f1_score(y_val, preds[version], average="macro"), 4)
        train_scores[version] = round(f1_score(y_train, fitted_model.predict(X_train), average="macro"), 4)
    return scores, preds, train_scores


def result_row(step, scores, train_scores, keep):
    """One row of the results table: validation score of each version, means and overfitting."""
    val_mean = np.mean(list(scores.values()))
    train_mean = np.mean(list(train_scores.values()))
    return {"Step": step, **scores, "Mean val F1": round(val_mean, 4), "Mean train F1": round(train_mean, 4),
            "Overfitting": round(train_mean - val_mean, 4), "Kept": keep}




def best_of_each_representation(results, dummy_f1):
    """The best grid result of each representation, and how many times better than the dummy it is."""
    best = results.sort_values("Macro F1-Score", ascending=False).drop_duplicates("Representation")
    best = best.reset_index(drop=True)
    best["Times the Dummy"] = (best["Macro F1-Score"] / dummy_f1).round(1)
    return best


def version_summary(results, versions):
    """Mean and best grid score of each lyrics version, over all the representations and models."""
    summary = results.groupby("Lyrics version")["Macro F1-Score"].agg(["mean", "max"]).round(4)
    return summary.loc[versions]


def tuning_table(best_default, search_path, chosen_candidates):
    """Best grid result (default parameters) of each representation next to the tuned candidate we chose.
    chosen_candidates: {representation: row of the random search CSV}."""
    search = pd.read_csv(search_path)
    chosen = search.loc[list(chosen_candidates.values())].set_index("Representation")
    default = best_default.set_index("Representation")
    table = pd.DataFrame({
        "Lyrics version": default["Lyrics version"],
        "Default model": default["Model"],
        "Default Macro F1": default["Macro F1-Score"],
        "Default overfitting": default["Overfitting"],
        "Chosen tuned model": chosen["Model"],
        "Tuned Macro F1": chosen["Macro F1-Score"],
        "Tuned overfitting": chosen["Overfitting"],
    })
    table["Gain from tuning"] = (table["Tuned Macro F1"] - table["Default Macro F1"]).round(4)
    return table.sort_values("Tuned Macro F1", ascending=False)