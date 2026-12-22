"""Build the pystylo tutorial corpus from Project Gutenberg.

A pinned list of public-domain novels, each tagged with genre / period / gender /
nationality (and author, from the title). The script resolves each entry against
the Gutenberg catalogue, downloads the plain-text ebook, strips the Gutenberg
boilerplate, length-gates it, and writes the cleaned text gzipped plus a
metadata.csv. Re-running reuses already-downloaded raw files.

Usage:
    python build_corpus.py            # pull everything in PINS
    python build_corpus.py --report   # just re-print coverage from metadata.csv
"""

from __future__ import annotations

import gzip
import os
import re
import shutil
import sys
import time
import unicodedata
import urllib.request

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS_DIR = os.path.join(HERE, "corpus")
META_PATH = os.path.join(HERE, "metadata.csv")
SCRATCH = r"C:/Users/markj/AppData/Local/Temp/claude/s/941205661986/scratchpad"
RAW_DIR = os.path.join(SCRATCH, "raw2")
CATALOG = os.path.join(SCRATCH, "pg_catalog.csv.gz")
CATALOG_URL = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv.gz"

MIN_TOKENS = 17000  # drop editions too short to sample sensibly
UA = {"User-Agent": "pystylo-tutorial-corpus"}

# pass 2 pulls up to this many extra novels from each single-genre author already pinned
EXTRA_PER_AUTHOR = 3
# auto-pulled items that turned out not to be novels: plays, verse, essays/memoir,
# and multi-author anthologies mis-attributed to a single author. Excluded by id.
DROP_IDS = {
    318,    # London, John Barleycorn (memoir)
    323,    # Kipling, Verses 1889-1896 (poetry)
    790,    # Wilde, Lady Windermere's Fan (play)
    844,    # Wilde, The Importance of Being Earnest (play)
    1463,   # Gissing, The Private Papers of Henry Ryecroft (essays)
    1831,   # Thackeray, The Lock and Key Library (multi-author anthology)
    1852,   # Lytton, Lucile (verse novel)
    2038,   # Weyman, The Lock and Key Library (multi-author anthology)
    2043,   # Poe, The Lock and Key Library (multi-author anthology)
    3490,   # Barrie, The Admirable Crichton (play)
    4021,   # Barrie, Dear Brutus (play)
    5319,   # Grahame, Pagan Papers (essays)
    5397,   # Churchill, Dr. Jonathan (play)
    6039,   # Hope, Stories by English Authors (multi-author anthology)
    7487,   # Disraeli, Count Alarcos; a Tragedy (verse play)
    14717,  # Dreiser, Twelve Men (biographical non-fiction)
    19551,  # Carroll, Alice ... Retold in Words of One Syllable (adaptation, not Carroll)
}
# titles to skip in the auto-extra pass (collections, non-fiction, verse, fragments)
JUNK_RE = (r"\bvolume\b|\bvol\b|\bvol\.|\bworks\b|complete|poems|poetry|poetical|"
           r"\bverse\b|letters|essays|\bessay\b|memoir|biograph|correspondence|"
           r"\bplays\b|dramatic|selected|anthology|tales and novels|collected|"
           r"\bdiary\b|journal|sketches|speeches|posthumous|\blife of\b|miscellan")


def fold(s):
    """Strip accents so 'Bronte' matches catalogue 'Brontë'."""
    return "".join(c for c in unicodedata.normalize("NFKD", str(s))
                   if not unicodedata.combining(c))


def author_key(match):
    """A person-unique key, so the three Brontes don't collapse into one author."""
    return re.sub(r"[^A-Za-z0-9]", "", fold(match))


def norm_title(t):
    """Loose title key for de-duplicating editions within one author."""
    t = re.split(r"[:;(]", fold(t).lower())[0]
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    t = re.sub(r"\b(the|a|an)\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()

# Each entry: (author_regex, title_substring, genre, period, gender, nationality, force_id)
# period: early19 (1800-40) / victorian (1841-85) / late (1886-1920)
PINS = [
    # ===================== REALIST (focal) =====================
    ("Austen, Jane", "Pride and Prejudice", "realist", "early19", "F", "BR", None),
    ("Austen, Jane", "Sense and Sensibility", "realist", "early19", "F", "BR", None),
    ("Austen, Jane", "Mansfield Park", "realist", "early19", "F", "BR", None),
    ("Edgeworth, Maria", "The Absentee", "realist", "early19", "F", "BR", 1473),
    ("Edgeworth, Maria", "Castle Rackrent", "realist", "early19", "F", "BR", 1424),
    ("Burney, Fanny", "Evelina", "realist", "early19", "F", "BR", None),
    ("Ferrier, Susan", "Marriage", "realist", "early19", "F", "BR", None),
    ("Galt, John", "Annals of the Parish", "realist", "early19", "M", "BR", None),
    ("Peacock, Thomas Love", "Nightmare Abbey", "realist", "early19", "M", "BR", None),
    ("Sedgwick, Catharine", "Hope Leslie", "realist", "early19", "F", "US", None),
    ("Sedgwick, Catharine", "New-England Tale", "realist", "early19", "F", "US", None),
    ("Gaskell, Elizabeth", "North and South", "realist", "victorian", "F", "BR", None),
    ("Gaskell, Elizabeth", "Mary Barton", "realist", "victorian", "F", "BR", None),
    ("Gaskell, Elizabeth", "Cranford", "realist", "victorian", "F", "BR", None),
    ("Eliot, George", "Middlemarch", "realist", "victorian", "F", "BR", None),
    ("Eliot, George", "Mill on the Floss", "realist", "victorian", "F", "BR", None),
    ("Eliot, George", "Adam Bede", "realist", "victorian", "F", "BR", None),
    ("Oliphant, Mrs.", "Miss Marjoribanks", "realist", "victorian", "F", "BR", 41286),
    ("Trollope, Anthony", "The Warden", "realist", "victorian", "M", "BR", None),
    ("Trollope, Anthony", "Barchester Towers", "realist", "victorian", "M", "BR", None),
    ("Trollope, Anthony", "Doctor Thorne", "realist", "victorian", "M", "BR", None),
    ("Thackeray, William", "Vanity Fair", "realist", "victorian", "M", "BR", None),
    ("Dickens, Charles", "David Copperfield", "realist", "victorian", "M", "BR", None),
    ("Dickens, Charles", "Great Expectations", "realist", "victorian", "M", "BR", None),
    ("Dickens, Charles", "Oliver Twist", "realist", "victorian", "M", "BR", None),
    ("Stowe, Harriet", "Uncle Tom", "realist", "victorian", "F", "US", 203),
    ("Warner, Susan", "Wide, Wide World", "realist", "victorian", "F", "US", None),
    ("Alcott, Louisa", "Little Women", "realist", "victorian", "F", "US", None),
    ("Alcott, Louisa", "An Old-Fashioned Girl", "realist", "victorian", "F", "US", None),
    ("Hardy, Thomas", "Tess of the d'Urbervilles", "realist", "late", "M", "BR", None),
    ("Hardy, Thomas", "Far from the Madding Crowd", "realist", "late", "M", "BR", None),
    ("Hardy, Thomas", "Mayor of Casterbridge", "realist", "late", "M", "BR", None),
    ("Gissing, George", "New Grub Street", "realist", "late", "M", "BR", None),
    ("Gissing, George", "The Odd Women", "realist", "late", "M", "BR", None),
    ("Bennett, Arnold", "Old Wives' Tale", "realist", "late", "M", "BR", None),
    ("Ward, Humphry", "Robert Elsmere", "realist", "late", "F", "BR", 24898),
    ("Schreiner, Olive", "African Farm", "realist", "late", "F", "BR", None),
    ("James, Henry", "Washington Square", "realist", "late", "M", "US", None),
    ("James, Henry", "The Bostonians", "realist", "late", "M", "US", None),
    ("James, Henry", "The American", "realist", "late", "M", "US", None),
    ("Howells, William", "Silas Lapham", "realist", "late", "M", "US", None),
    ("Howells, William", "A Modern Instance", "realist", "late", "M", "US", None),
    ("Dreiser, Theodore", "Sister Carrie", "realist", "late", "M", "US", None),
    ("Wharton, Edith", "House of Mirth", "realist", "late", "F", "US", None),
    ("Wharton, Edith", "Age of Innocence", "realist", "late", "F", "US", None),
    ("Wharton, Edith", "Ethan Frome", "realist", "late", "F", "US", None),
    ("Chopin, Kate", "The Awakening", "realist", "late", "F", "US", 160),
    ("Cather, Willa", "O Pioneers", "realist", "late", "F", "US", None),
    ("Cather, Willa", "My Antonia", "realist", "late", "F", "US", None),
    ("Jewett, Sarah", "Pointed Firs", "realist", "late", "F", "US", None),
    # ===================== GOTHIC / SENSATION =====================
    ("Shelley, Mary", "Frankenstein", "gothic", "early19", "F", "BR", 84),
    ("Shelley, Mary", "The Last Man", "gothic", "early19", "F", "BR", None),
    ("Radcliffe, Ann", "Mysteries of Udolpho", "gothic", "early19", "F", "BR", None),
    ("Radcliffe, Ann", "The Italian", "gothic", "early19", "F", "BR", None),
    ("Maturin, Charles", "Melmoth", "gothic", "early19", "M", "BR", None),
    ("Poe, Edgar", "Works of Edgar Allan Poe", "gothic", "early19", "M", "US", 2147),
    ("Poe, Edgar", "Works of Edgar Allan Poe", "gothic", "early19", "M", "US", 2148),
    ("Brown, Charles Brockden", "Wieland", "gothic", "early19", "M", "US", None),
    ("Braddon, M. E.", "Lady Audley", "gothic", "victorian", "F", "BR", None),
    ("Braddon, M. E.", "Aurora Floyd", "gothic", "victorian", "F", "BR", None),
    ("Wood, Henry", "East Lynne", "gothic", "victorian", "F", "BR", None),
    ("Collins, Wilkie", "Woman in White", "gothic", "victorian", "M", "BR", None),
    ("Le Fanu", "Uncle Silas", "gothic", "victorian", "M", "BR", None),
    ("Le Fanu", "In a Glass Darkly", "gothic", "victorian", "M", "BR", None),
    ("Hawthorne, Nathaniel", "The Scarlet Letter", "gothic", "victorian", "M", "US", None),
    ("Hawthorne, Nathaniel", "Seven Gables", "gothic", "victorian", "M", "US", None),
    ("Stoker, Bram", "Dracula", "gothic", "late", "M", "BR", None),
    ("Stoker, Bram", "Jewel of Seven Stars", "gothic", "late", "M", "BR", None),
    ("Wilde, Oscar", "Dorian Gray", "gothic", "late", "M", "BR", None),
    ("Stevenson, Robert", "Jekyll", "gothic", "late", "M", "BR", None),
    ("Corelli, Marie", "Sorrows of Satan", "gothic", "late", "F", "BR", None),
    # ===================== ADVENTURE / DETECTIVE =====================
    ("Collins, Wilkie", "The Moonstone", "adventure", "victorian", "M", "BR", None),
    ("Reade, Charles", "Never Too Late to Mend", "adventure", "victorian", "M", "BR", None),
    ("Doyle, Arthur", "Adventures of Sherlock Holmes", "adventure", "late", "M", "BR", None),
    ("Doyle, Arthur", "Hound of the Baskervilles", "adventure", "late", "M", "BR", None),
    ("Doyle, Arthur", "Sign of the Four", "adventure", "late", "M", "BR", None),
    ("Haggard, H. Rider", "King Solomon's Mines", "adventure", "late", "M", "BR", None),
    ("Haggard, H. Rider", "She", "adventure", "late", "M", "BR", None),
    ("Stevenson, Robert", "Treasure Island", "adventure", "late", "M", "BR", None),
    ("Stevenson, Robert", "Kidnapped", "adventure", "late", "M", "BR", None),
    ("Henty, G. A.", "With Clive in India", "adventure", "late", "M", "BR", None),
    ("Hope, Anthony", "Prisoner of Zenda", "adventure", "late", "M", "BR", None),
    ("Buchan, John", "Thirty-Nine Steps", "adventure", "late", "M", "BR", None),
    ("Orczy", "Scarlet Pimpernel", "adventure", "late", "F", "BR", None),
    ("London, Jack", "Call of the Wild", "adventure", "late", "M", "US", None),
    ("London, Jack", "White Fang", "adventure", "late", "M", "US", None),
    ("Cooper, James Fenimore", "Last of the Mohicans", "adventure", "early19", "M", "US", None),
    ("Cooper, James Fenimore", "The Deerslayer", "adventure", "early19", "M", "US", None),
    ("Green, Anna Katharine", "Leavenworth Case", "adventure", "late", "F", "US", None),
    ("Burroughs, Edgar Rice", "Tarzan of the Apes", "adventure", "late", "M", "US", None),
    ("Wister, Owen", "The Virginian", "adventure", "late", "M", "US", None),
    # ===================== CHILDREN'S =====================
    ("Carroll, Lewis", "Alice's Adventures in Wonderland", "children", "victorian", "M", "BR", None),
    ("Carroll, Lewis", "Through the Looking-Glass", "children", "victorian", "M", "BR", None),
    ("MacDonald, George", "Princess and the Goblin", "children", "victorian", "M", "BR", None),
    ("MacDonald, George", "Back of the North Wind", "children", "victorian", "M", "BR", None),
    ("Kingsley, Charles", "Water-Babies", "children", "victorian", "M", "BR", None),
    ("Ballantyne, R. M.", "Coral Island", "children", "victorian", "M", "BR", None),
    ("Grahame, Kenneth", "Wind in the Willows", "children", "late", "M", "BR", None),
    ("Kipling, Rudyard", "The Jungle Book", "children", "late", "M", "BR", None),
    ("Kipling, Rudyard", "Kim", "children", "late", "M", "BR", None),
    ("Barrie, J. M.", "Peter", "children", "late", "M", "BR", None),
    ("Nesbit, E.", "Five Children", "children", "late", "F", "BR", None),
    ("Nesbit, E.", "Railway Children", "children", "late", "F", "BR", None),
    ("Burnett, Frances", "Secret Garden", "children", "late", "F", "BR", None),
    ("Burnett, Frances", "Little Princess", "children", "late", "F", "BR", None),
    ("Baum, L. Frank", "Wonderful Wizard of Oz", "children", "late", "M", "US", None),
    ("Baum, L. Frank", "Marvelous Land of Oz", "children", "late", "M", "US", None),
    ("Twain, Mark", "Tom Sawyer", "children", "late", "M", "US", None),
    ("Twain, Mark", "Huckleberry Finn", "children", "late", "M", "US", None),
    ("Wiggin, Kate Douglas", "Rebecca of Sunnybrook", "children", "late", "F", "US", None),
    ("Porter, Eleanor", "Pollyanna", "children", "late", "F", "US", None),
    ("Montgomery, L. M.", "Anne of Green Gables", "children", "late", "F", "CA", None),
    # ===================== HISTORICAL =====================
    ("Scott, Walter", "Waverley", "historical", "early19", "M", "BR", None),
    ("Scott, Walter", "Ivanhoe", "historical", "early19", "M", "BR", None),
    ("Scott, Walter", "Rob Roy", "historical", "early19", "M", "BR", None),
    ("Lytton", "Last Days of Pompeii", "historical", "victorian", "M", "BR", None),
    ("Dickens, Charles", "Tale of Two Cities", "historical", "victorian", "M", "BR", None),
    ("Reade, Charles", "Cloister and the Hearth", "historical", "victorian", "M", "BR", None),
    ("Kingsley, Charles", "Hypatia", "historical", "victorian", "M", "BR", None),
    ("Blackmore, R. D.", "Lorna Doone", "historical", "victorian", "M", "BR", None),
    ("Eliot, George", "Romola", "historical", "victorian", "F", "BR", None),
    ("Ainsworth, William", "Tower of London", "historical", "victorian", "M", "BR", None),
    ("Doyle, Arthur", "The White Company", "historical", "late", "M", "BR", None),
    ("Crane, Stephen", "Red Badge of Courage", "historical", "late", "M", "US", None),
    ("Churchill, Winston", "Richard Carvel", "historical", "late", "M", "US", None),
    ("Weyman, Stanley", "Under the Red Robe", "historical", "late", "M", "BR", None),
    # ===================== ROUND 2: fix misses + strengthen thin female cells =====================
    ("Cather, Willa", "ntonia", "realist", "late", "F", "US", None),           # fix: "My Ántonia"
    ("Sedgwick, Catharine", "New England Tale", "realist", "early19", "F", "US", None),
    ("Morier, James", "Hajji Baba", "realist", "early19", "M", "BR", None),    # scarce early19 male
    ("Shelley, Mary", "Valperga", "historical", "early19", "F", "BR", None),   # female historical
    ("Yonge, Charlotte", "Chaplet of Pearls", "historical", "victorian", "F", "BR", None),
    ("Rinehart, Mary Roberts", "Circular Staircase", "adventure", "late", "F", "US", None),
    ("Meade, L. T.", "Diary of a Doctor", "adventure", "late", "F", "BR", None),
    ("Green, Anna Katharine", "That Affair Next Door", "adventure", "late", "F", "US", None),
    # ===================== ROUND 3: deepen Victorian realist (the weak gender cell) =====================
    # female Victorian realist
    ("Bronte, Charlotte", "Jane Eyre", "realist", "victorian", "F", "BR", None),
    ("Bronte, Charlotte", "Villette", "realist", "victorian", "F", "BR", None),
    ("Bronte, Charlotte", "Shirley", "realist", "victorian", "F", "BR", None),
    ("Bronte, Anne", "Tenant of Wildfell", "realist", "victorian", "F", "BR", None),
    ("Bronte, Anne", "Agnes Grey", "realist", "victorian", "F", "BR", None),
    ("Bronte, Emily", "Wuthering Heights", "realist", "victorian", "F", "BR", None),
    ("Gaskell, Elizabeth", "Wives and Daughters", "realist", "victorian", "F", "BR", None),
    ("Gaskell, Elizabeth", "Ruth", "realist", "victorian", "F", "BR", None),
    ("Oliphant, Mrs.", "Salem Chapel", "realist", "victorian", "F", "BR", None),
    ("Yonge, Charlotte", "Heir of Redclyffe", "realist", "victorian", "F", "BR", None),
    ("Craik", "John Halifax", "realist", "victorian", "F", "BR", None),
    # male Victorian realist
    ("Meredith, George", "The Egoist", "realist", "victorian", "M", "BR", None),
    ("Meredith, George", "Diana of the Crossways", "realist", "victorian", "M", "BR", None),
    ("Disraeli, Benjamin", "Sybil", "realist", "victorian", "M", "BR", None),
    ("Reade, Charles", "Griffith Gaunt", "realist", "victorian", "M", "BR", None),
    ("Kingsley, Charles", "Alton Locke", "realist", "victorian", "M", "BR", None),
    ("Trollope, Anthony", "Last Chronicle of Barset", "realist", "victorian", "M", "BR", None),
    ("Trollope, Anthony", "Phineas Finn", "realist", "victorian", "M", "BR", None),
    ("Dickens, Charles", "Bleak House", "realist", "victorian", "M", "BR", None),
    ("Dickens, Charles", "Dombey and Son", "realist", "victorian", "M", "BR", None),
    # decouple late-realist nationality + a little more early19 depth
    ("Norris, Frank", "McTeague", "realist", "late", "M", "US", None),
    ("Ward, Humphry", "Marcella", "realist", "late", "F", "BR", None),
    ("Galt, John", "The Provost", "realist", "early19", "M", "BR", None),
    ("Ferrier, Susan", "The Inheritance", "realist", "early19", "F", "BR", None),
]

START_RE = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
                      re.IGNORECASE | re.DOTALL)
END_RE = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", re.IGNORECASE)


def load_catalog():
    if not os.path.exists(CATALOG):
        urllib.request.urlretrieve(CATALOG_URL, CATALOG)
    df = pd.read_csv(CATALOG, dtype=str).fillna("")
    df = df[(df["Type"] == "Text") & (df["Language"] == "en")].copy()
    df["Text#"] = pd.to_numeric(df["Text#"], errors="coerce")
    df["AF"] = df["Authors"].map(lambda s: fold(s).lower())  # accent-folded for matching
    df["TF"] = df["Title"].map(lambda s: fold(s).lower())
    return df


def resolve(df, author, title, force_id):
    if force_id is not None:
        return int(force_id)
    af, tf = fold(author).lower(), fold(title).lower()
    m = df[df["AF"].str.contains(re.escape(af)) & df["TF"].str.contains(re.escape(tf))]
    if m.empty:
        return None
    return int(m.sort_values("Text#").iloc[0]["Text#"])


def fetch_raw(book_id):
    dest = os.path.join(RAW_DIR, f"{book_id}.txt")
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        return open(dest, "r", encoding="utf-8", errors="replace").read()
    url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = r.read()
            with open(dest, "wb") as fh:
                fh.write(data)
            return data.decode("utf-8", "replace")
        except Exception as e:
            if attempt == 2:
                print(f"  FETCH FAIL {book_id}: {e}")
                return None
            time.sleep(2)


def clean(text):
    m = START_RE.search(text)
    if m:
        text = text[m.end():]
    m = END_RE.search(text)
    if m:
        text = text[:m.start()]
    return text.strip()


def coverage(df):
    print("\nBOOKS:", len(df), " TOTAL tokens:", f"{df.tokens.sum():,}",
          " min:", int(df.tokens.min()), " median:", int(df.tokens.median()))
    print("\nauthors per genre:", df.groupby("genre")["author"].nunique().to_dict())
    print("\ngenre x period:\n", pd.crosstab(df.genre, df.period))
    print("\ngenre x gender:\n", pd.crosstab(df.genre, df.gender))
    print("\ngenre x nationality:\n", pd.crosstab(df.genre, df.nat))
    r = df[df.genre == "realist"]
    print("\nFOCAL realist period x gender:\n", pd.crosstab(r.period, r.gender))
    print("\nFOCAL realist period x nationality:\n", pd.crosstab(r.period, r.nat))
    print("\nrepeat-work authors:",
          {a: n for a, n in df.author.value_counts().items() if n > 1})


def main():
    if "--report" in sys.argv:
        coverage(pd.read_csv(META_PATH))
        return
    import pystylo
    os.makedirs(RAW_DIR, exist_ok=True)
    if os.path.isdir(CORPUS_DIR):           # slugs change with the keying scheme; rebuild clean
        shutil.rmtree(CORPUS_DIR)
    os.makedirs(CORPUS_DIR, exist_ok=True)
    df = load_catalog()

    rows, misses, shorts = [], [], []
    seen_ids = set()
    used_titles = {}       # author_key -> {norm_title}
    author_genres = {}     # author_key -> {genre}
    author_info = {}       # author_key -> (match, period, gender, nat)

    def add_book(bid, akey, title, genre, period, gender, nat, source):
        if bid in DROP_IDS:
            return None
        raw = fetch_raw(bid)
        if raw is None:
            return None
        ntok = len(pystylo.tokenize(clean(raw)))
        if ntok < MIN_TOKENS:
            shorts.append((akey, title[:28], ntok))
            return None
        body = clean(raw)
        slug = f"{akey}_{genre}_{bid}"
        with gzip.open(os.path.join(CORPUS_DIR, slug + ".txt.gz"), "wt", encoding="utf-8") as fh:
            fh.write(body)
        rows.append({"id": bid, "author": akey, "title": title[:60], "genre": genre,
                     "period": period, "gender": gender, "nat": nat,
                     "slug": slug, "tokens": ntok, "source": source})
        seen_ids.add(bid)
        used_titles.setdefault(akey, set()).add(norm_title(title))
        return ntok

    # ---- pass 1: the pinned, hand-chosen titles ----
    for author, title, genre, period, gender, nat, fid in PINS:
        akey = author_key(author)
        author_genres.setdefault(akey, set()).add(genre)
        author_info[akey] = (author, period, gender, nat)
        tag = f"{akey}/{title[:26]}"
        bid = resolve(df, author, title, fid)
        if bid is None:
            misses.append(tag)
            print(f"MISS   {tag}")
            continue
        if bid in seen_ids:
            print(f"DUP    {tag} -> {bid} (skip)")
            continue
        ntok = add_book(bid, akey, title, genre, period, gender, nat, "pin")
        print((f"OK     {tag} -> {bid} ({ntok} tok)") if ntok else f"SHORT  {tag} -> {bid}")
        time.sleep(0.3)

    # ---- pass 2: more novels from the SAME authors (single-genre authors only,
    #      so the auto-tag stays clean; genre-spanning authors are skipped) ----
    for akey, genres in list(author_genres.items()):
        if len(genres) != 1:
            continue
        genre = next(iter(genres))
        match, period, gender, nat = author_info[akey]
        af = fold(match).lower()
        cand = df[df["AF"].str.contains(re.escape(af))
                  & ~df["TF"].str.contains(JUNK_RE)
                  & df["LoCC"].str.contains("P")].sort_values("Text#")
        want = EXTRA_PER_AUTHOR
        for _, c in cand.iterrows():
            if want <= 0:
                break
            bid = int(c["Text#"])
            if bid in seen_ids or norm_title(c["Title"]) in used_titles.get(akey, set()):
                continue
            ntok = add_book(bid, akey, c["Title"], genre, period, gender, nat, "extra")
            if ntok:
                print(f"EXTRA  {akey}/{c['Title'][:30]} -> {bid} ({ntok} tok)")
                want -= 1
                time.sleep(0.3)

    out = pd.DataFrame(rows).sort_values(["genre", "period", "gender", "author"])
    out.to_csv(META_PATH, index=False)
    print("\n==================== SUMMARY ====================")
    print("kept:", len(out),
          " pins:", int((out.source == "pin").sum()),
          " extras:", int((out.source == "extra").sum()),
          " misses:", len(misses), " shorts:", len(shorts))
    if misses:
        print("MISSES:", misses)
    coverage(out)


if __name__ == "__main__":
    main()
