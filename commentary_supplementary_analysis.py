"""
Does removing words from a trial lower classification accuracy? Code for my commentary's Table S1.

Classification follows Chuyin et al. (2026): a trial is assigned to the image whose
reference (the summed word vectors of the other observers) is most similar to it.

Ours: Hirschhorn & Mudrik 2024 processed words.
Theirs: Chuyin et al. 2022 67ms procedure unchanged.

Comparison between the two datasets, as reported by Chuyin et al. (2026)

The words and vectors read here are saved for an R script with the same name, which compares them with the ones R loads.

"""
import io
import itertools
import lzma
import struct
import warnings

import numpy as np
import pandas as pd
import rdata


MAX_REMOVED = 4
N_WORDS = 5  # ours: words a trial must have (different, each with a vector) to be classified
assert MAX_REMOVED < N_WORDS

"""
Raw words
"""

def image_number(stim_name):
    # NoC analysis.Rmd 864-867: the image number in our file names, as in their data
    return int(stim_name[-11:-4])


def read_ours(path, drop_repeats):
    wide = pd.read_csv(path, dtype=str, keep_default_na=False)  # every cell as text, empty cells stay empty
    assert not wide.duplicated(["participant", "stim_name"]).any()
    # ten observers per image, as assumed in NoC analysis.Rmd 555
    assert (wide.groupby("stim_name").size() == 10).all()
    """
    NoC analysis.Rmd 73-79 (create_df; called on line 92): observers numbered 1-10 within image
    The row order of THIS file is the order Chuyin et al. 2026 had when copying my data
    ("H&M data/preregistered_df.csv"; NoC analysis.Rmd 43). Their procedure on this file in this
    order gives t(385) = 16.01 against their 67 ms data, the value they report (NoC analysis.Rmd 898-910).
    Their column selection (NoC analysis.Rmd 91: columns 11:25) also fits this file.
    """
    wide["idx"] = wide.groupby("stim_name").cumcount() + 1  # file order, as in their create_df
    wide["image"] = [image_number(stim_name) for stim_name in wide["stim_name"]]
    assert wide["image"].nunique() == wide["stim_name"].nunique()
    # from one row per trial (five word columns) to one row per word
    blocks = []
    for i in range(1, 6):
        block = wide[["image", "idx", f"word_{i}.text"]].copy()
        block.columns = ["image", "idx", "word"]
        blocks.append(block)
    words = pd.concat(blocks, ignore_index=True)
    words = words[words["word"] != ""]
    if drop_repeats:
        """
        MY 2024 pipeline: analyze_data.py 309-330 (assert_no_duplicate_resps_within_subject), called on its line 834,
        after this file was saved (analyze_data.py 297); not in NoC analysis.Rmd (create_df, 64-82)
        """
        words = words.drop_duplicates(["image", "idx", "word"])  # a word repeated within a trial counts once
    return words


def read_ours_images(path):
    """The image numbers of one of our experiments."""
    wide = pd.read_csv(path, dtype=str, keep_default_na=False)
    return set(image_number(stim_name) for stim_name in wide["stim_name"])


def read_theirs(path, soa="67"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the file's other tables have R classes that rdata does not know
        r_objects = rdata.read_rda(path)  # everything saved in their file
    resp = r_objects["all_response"]  # their table of responses
    """
    Chuyin et al. 2026 procedure, keeping one SOA
    """
    resp = resp[resp["soa"].astype(str) == soa]
    # NoC analysis.Rmd 563: sbj_idx is read from preprocessed.RData, not computed
    words = pd.DataFrame({"image": resp["img_id"].astype(int),
                          "idx": resp["sbj_idx"].astype(int),
                          "word": resp["stem_word"].astype(str)})
    assert not words["word"].isin(["", "nan", "None"]).any()
    words["word"] = words["word"].str.replace(", ", "-", n=3, regex=False)  # their Rmd, lines 36-38
    trials = words.groupby(["image", "idx"]).size()
    assert (trials.groupby("image").size() == 10).all()  # ten trials per image
    assert (trials == 5).all()  # five entries per trial
    return words


"""
Embeddings
Reads only the wanted words from Chuyin's GloVe file (a vector of words followed by a list of 300-number vectors)
"""

def read_glove(path, wanted):
    """
    Open glove_commoncrawl_300d.RData from Chuyin's data and return a dict {word: 300-number vector},
    keeping only words that appear in the two datasets.
    Chuyin's script loads this file in NoC analysis.Rmd:
    (line 57) Crawl = data_wordvec_load(file = './glove_commoncrawl_300d.RData'), then in 443-456 they look up
    words with data_wordvec_subset(Crawl, ...). So my read_glove replaces their line 57, and the dict lookup
    in "vector" below replaces 443-456

    "wanted" = every reported word in both datasets, plus parts of hyphenated words

    """
    # R's codes for the kinds of elements in an .RData file
    PAIRLIST, SYMBOL, STRING, LIST, STRING_VECTOR, NUMBER_VECTOR = 2, 1, 9, 19, 16, 14
    # the file is xz-compressed; read it in steps of 16 MB
    f = io.BufferedReader(lzma.open(path, "rb"), buffer_size=16 * 1024 * 1024)

    def integer():
        return struct.unpack(">i", f.read(4))[0]  # a 4-byte integer, as R writes it

    def header(expected_type):
        flags = integer()
        assert flags & 0xFF == expected_type, (flags, expected_type)  # the last byte of the flags is the type
        return integer()  # length

    assert f.read(7) == b"RDX3\nX\n"  # how an .RData file starts
    f.read(12)  # format version numbers
    f.read(integer())  # text encoding
    assert integer() & 0xFF == PAIRLIST  # a named object ...
    assert integer() & 0xFF == SYMBOL  # ... its name ...
    f.read(header(STRING))
    assert header(LIST) == 2  # ... holding two columns
    n_words = header(STRING_VECTOR)  # column 1: the words
    vocabulary = []
    for i in range(n_words):
        vocabulary.append(f.read(header(STRING)).decode("utf-8"))
    assert header(LIST) == n_words  # column 2: one vector per word
    glove = {}
    for word in vocabulary:
        assert header(NUMBER_VECTOR) == 300
        raw = f.read(300 * 8)  # 300 numbers of 8 bytes each
        if word in wanted:
            assert word not in glove
            glove[word] = np.frombuffer(raw, dtype=">f8").astype(float)  # ">f8": 8-byte numbers, as R writes them
    return glove


def vector(word, glove):
    """The word's vector; if the word is unknown, the sum of its hyphen-separated parts."""
    # NoC analysis.Rmd 443, 450-452: word found in GloVe, use its vector
    if word in glove:
        return glove[word]
    # NoC analysis.Rmd 444-449: word not found, split on "-"; 472: parts without a vector skipped
    parts = [glove[p] for p in word.split("-") if p in glove]
    # NoC analysis.Rmd 473, 476: parts added up (their division by row count leaves cosine unchanged)
    if len(parts) == 0:
        return None
    return np.sum(parts, axis=0)


def save_for_r(wanted, glove, words_path, vectors_path):
    """Every wanted word and whether it was found (csv), and the vectors of the found words in the same order."""
    order = sorted(wanted)
    found = [word for word in order if word in glove]
    table = pd.DataFrame({"word": order, "found": [int(word in glove) for word in order]})
    table.to_csv(words_path, index=False)
    vectors = np.stack([glove[word] for word in found])  # table: one row per found word (word x 300)
    vectors.astype("<f8").tofile(vectors_path)  # "<f8": 8-byte numbers, row by row


"""
Classification
"""

def classify(words, glove, full_trials_only):
    """One row per classified trial: its image and, for 0..MAX_REMOVED words removed, the share of its versions
    that are assigned to this image. full_trials_only: classify only trials with N_WORDS words that have a vector."""
    vectors = [vector(w, glove) for w in words["word"]]
    known = np.array([v is not None for v in vectors])  # True for the words that have a vector
    # NoC analysis.Rmd 472: words without a vector are skipped
    V = np.stack([v for v in vectors if v is not None])  # table: one row per word that has a vector (word x 300)
    # images: the image numbers, sorted; img: for every word, the row of its image in "images"
    images, img = np.unique(words["image"].to_numpy()[known], return_inverse=True)
    idx = words["idx"].to_numpy()[known]  # for every word, the number (1-10) of its observer

    # NoC analysis.Rmd 499, 505-518: reference of an image = its other nine observers (total - own)
    total = np.zeros((len(images), 300))  # one row per image
    np.add.at(total, img, V)  # add every word's vector to its image's row
    trials = []
    # NoC analysis.Rmd 497: one round per observer number
    for left_out in np.unique(idx):
        # NoC analysis.Rmd 498: the trials classified in this round
        mine = idx == left_out
        # NoC analysis.Rmd 499: this round's observers are left out of every image's reference
        own = np.zeros_like(total)  # zeros, in the shape of "total"
        np.add.at(own, img[mine], V[mine])  # add each of these words' vectors to its image's row
        reference = total - own                              # the other observers' words, per image
        # NoC analysis.Rmd 540 uses cosine similarity; scaling here makes the product below rank by it
        norms = np.linalg.norm(reference, axis=1, keepdims=True)  # the length of each image's reference
        assert (norms > 0).all()
        reference = reference / norms
        # NoC analysis.Rmd 527, 532, 535: one classified trial at a time
        for shown in np.unique(img[mine]):
            trial = V[mine & (img == shown)]                 # this observer's words for this image
            # not in NoC analysis.Rmd: only trials with N_WORDS usable words are classified (ours)
            if full_trials_only and len(trial) != N_WORDS:
                continue
            hits = {"image": images[shown]}
            # removed = 0 is NoC analysis.Rmd 535-543; removed > 0 is not in their script
            for removed in range(MAX_REMOVED + 1):
                kept = len(trial) - removed
                # NoC analysis.Rmd 536: trial with no usable word is skipped (a miss)
                if kept < 1:
                    assert not full_trials_only
                    hits[removed] = 0                        # no words left: counted as a miss
                    continue
                # every version of this trial that keeps "kept" of its words; a version is the sum of the kept vectors
                versions = []
                for kept_words in itertools.combinations(range(len(trial)), kept):
                    versions.append(trial[list(kept_words)].sum(axis=0))
                versions = np.stack(versions)  # list of vectors -> table (versions x 300)
                # NoC analysis.Rmd 540-543: pick the most similar image; a hit if it is the image shown
                similarity = versions @ reference.T  # matrix product: every version with every image
                chosen = similarity.argmax(axis=1)  # the most similar image, for every version
                hits[removed] = (chosen == shown).mean()  # share of this trial's versions that are hits
            trials.append(hits)
    return pd.DataFrame(trials)


def paired_t(rate_a, rate_b, images):
    """t of the paired differences between two matching rates over the given images, and its degrees of freedom."""
    difference = (rate_a[images] - rate_b[images]).to_numpy()
    t = difference.mean() / (difference.std(ddof=1) / np.sqrt(len(difference)))
    return t, len(difference) - 1


if __name__ == "__main__":

    # My data (Hirschhorn & Mudrik 2024)
    ours_path = r"...\experiment_df_words_lemmatized.csv"
    ours_exploratory_path = r"...\experiment_df_words_lemmatized.csv"
    ours_replication_path = r"...\experiment_df_words_lemmatized.csv"
    # Analysis code archive of Chuyin et al. 2026 ("NoC analysis.Rmd" is in the same folder)
    theirs_path = r"...\fetk2-osfstorage-Analysis code-archive\preprocessed.RData"
    glove_path = r"...\fetk2-osfstorage-Analysis code-archive\glove_commoncrawl_300d.RData"
    # outputs
    table_path = r"...\supplementary_table_s1.csv"
    comparison_path = r"...\supplementary_comparison.csv"
    words_for_r_path = r"...\supplementary_python_words.csv"
    vectors_for_r_path = r"...\supplementary_python_vectors.f64"

    ours_words = read_ours(ours_path, drop_repeats=True)
    ours_words_as_entered = read_ours(ours_path, drop_repeats=False)
    theirs_words = read_theirs(theirs_path)

    """
    the words to load from GloVe (NoC analysis.Rmd 444-449)
    """
    wanted = set()
    for words in [ours_words_as_entered, theirs_words]:
        for word in words["word"]:
            wanted.add(word)
            for part in word.split("-"):
                wanted.add(part)
    wanted.discard("")  # the parts of an entry that is only "-"
    glove = read_glove(glove_path, wanted)
    save_for_r(wanted, glove, words_for_r_path, vectors_for_r_path)

    """
    Table S1
    """
    # dataset name: (its words, classify only trials with N_WORDS words?)
    datasets = {"Hirschhorn & Mudrik (2024) preregistered intact": (ours_words, True),
                "Chuyin et al. (2022) 67ms": (theirs_words, False)}
    rows = []
    for name in datasets:
        words, full_trials_only = datasets[name]
        n_images = words["image"].nunique()
        n_trials = 10 * n_images  # ten observers per image
        trials = classify(words, glove, full_trials_only)
        # NoC analysis.Rmd 555: hits out of ten trials per image (theirs); ours: out of the classified trials
        n_classified = len(trials) if full_trials_only else n_trials
        for removed in range(MAX_REMOVED + 1):
            rows.append({"dataset": name, "images": n_images, "chance_pct": round(100 / n_images, 2),
                         "trials_classified": n_classified, "trials_total": n_trials, "words_removed": removed,
                         "accuracy_pct": round(100 * trials[removed].sum() / n_classified, 2)})
    table = pd.DataFrame(rows)
    table.to_csv(table_path, index=False)
    print(table.to_string(index=False))

    """
    The comparison between the two datasets reported by Chuyin et al. 2026 (NoC analysis.Rmd 898-910):
    all trials, no word removed, over the images that are in all four datasets they compare (theirs and three of ours)
    """
    # NoC analysis.Rmd 555: an image's matching rate is its hits out of ten trials
    ours_trials = classify(ours_words_as_entered, glove, False)
    ours_rate = ours_trials.groupby("image")[0].sum() / 10
    theirs_trials = classify(theirs_words, glove, False)
    theirs_rate = theirs_trials.groupby("image")[0].sum() / 10
    common = set(ours_rate.index) & set(theirs_rate.index)
    common = common & read_ours_images(ours_exploratory_path) & read_ours_images(ours_replication_path)
    t, df = paired_t(ours_rate, theirs_rate, sorted(common))
    comparison = pd.DataFrame([{"comparison": "Hirschhorn & Mudrik (2024) preregistered intact vs. Chuyin et al. (2022) 67ms",
                                "images": len(common), "df": df, "t": round(t, 2)}])
    comparison.to_csv(comparison_path, index=False)
    print(comparison.to_string(index=False))
