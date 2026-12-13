# Visualization
import matplotlib.pyplot as plt
import seaborn as sns


def plot_f1_bars(data, x, y="Macro F1-Score", hue=None, title="", xlabel="", ylim=(0, 1.0),
                 figsize=(12, 5), color="skyblue", palette=None, rotation=0):
    """Bar chart of F1 scores, used for every model comparison in Notebook 3."""
    plt.figure(figsize=figsize)
    if hue is None:
        sns.barplot(data=data, x=x, y=y, color=color)
    else:
        sns.barplot(data=data, x=x, y=y, hue=hue, palette=palette)
        plt.legend(title=hue, bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel(xlabel or x, fontsize=12)
    plt.ylabel(y, fontsize=12)
    plt.xticks(rotation=rotation)
    plt.ylim(*ylim)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.show()




def plot_overrepresented_terms(terms_by_genre, title, ncols=3):
    """One panel per genre: % of the genre's songs that contain each term (dark bar)
    next to the % of the songs of all the other genres (light bar). Used in Section 6.2 of Notebook 2."""
    nrows = -(-len(terms_by_genre) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows))
    for ax, (genre, table) in zip(axes.flatten(), terms_by_genre.items()):
        long = table.rename_axis("term").reset_index().melt(id_vars="term", var_name="Songs", value_name="%")
        sns.barplot(data=long, x="%", y="term", hue="Songs", palette=["steelblue", "lightgray"], ax=ax)
        ax.set_title(genre, fontweight="bold")
        ax.set_xlabel("% of songs that contain the term")
        ax.set_ylabel("")
        ax.legend(fontsize=8, loc="lower right")
    for ax in axes.flatten()[len(terms_by_genre):]:
        ax.set_visible(False)
    plt.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_rank_frequency(occurrences_per_word, songs_per_word):
    """Rank-frequency plot of the vocabulary on log scales (left) and number of words found
    in 1, 2, ..., 10 songs (right). Used in Section 6.3 of Notebook 2."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    frequencies = occurrences_per_word.sort_values(ascending=False).values
    axes[0].loglog(range(1, len(frequencies) + 1), frequencies, color="steelblue")
    axes[0].set_title("Word Frequency by Rank (log scales)", fontweight="bold")
    axes[0].set_xlabel("Rank of the word (1 = most frequent)")
    axes[0].set_ylabel("Number of occurrences")
    songs = songs_per_word.clip(upper=11).value_counts().sort_index()
    songs.index = [str(i) if i <= 10 else "11+" for i in songs.index]
    sns.barplot(x=songs.index, y=songs.values, color="skyblue", ax=axes[1])
    axes[1].set_title("Number of Words Found in N Songs", fontweight="bold")
    axes[1].set_xlabel("Number of songs that contain the word")
    axes[1].set_ylabel("Number of distinct words")
    plt.tight_layout()
    plt.show()



def plot_grid_heatmap(results, versions, dummy_f1):
    """Heatmap of the grid: one row per representation and model, one column per lyrics version (Macro F1)."""
    data = results.pivot_table(index=["Representation", "Model"], columns="Lyrics version", values="Macro F1-Score")
    data = data[versions]                                                  # columns in the order of the preprocessing
    data = data.loc[data.max(axis=1).sort_values(ascending=False).index]  # best combinations at the top
    plt.figure(figsize=(9, 10))
    sns.heatmap(data, annot=True, fmt=".3f", cmap="Blues", linewidths=0.5, cbar_kws={"label": "Validation Macro F1"})
    plt.title(f"Macro F1 by Lyrics Version, Representation and Model (Dummy = {dummy_f1})",
              fontsize=14, fontweight="bold")
    plt.xlabel("Lyrics version")
    plt.ylabel("Representation | Model")
    plt.tight_layout()
    plt.show()