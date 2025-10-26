import re
from typing import Dict

from nltk.tokenize import sent_tokenize

import spacy
from wordfreq import zipf_frequency

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load('en_core_web_sm')
        except Exception:
            from spacy.cli import download
            download('en_core_web_sm')
            _nlp = spacy.load('en_core_web_sm')
    return _nlp


def _words(text: str):
    return re.findall(r"[A-Za-z']+", text)


def compute_metrics(text: str) -> Dict:
    sents = sent_tokenize(text)
    num_words_per_sent = [
        len(_words(s))
        for s in sents
        if len(_words(s)) > 0
    ]
    avg_len = (
        sum(num_words_per_sent) / len(num_words_per_sent)
    ) if num_words_per_sent else 0.0

    words = [w.lower() for w in _words(text)]
    uniq = set(words)
    ttr = (len(uniq) / len(words)) if words else 0.0

    # Passive ratio estimation via spaCy parse
    nlp = _get_nlp()
    passive_count = 0
    for s in sents:
        doc = nlp(s)
        nsubjpass = any(t.dep_ == 'nsubjpass' for t in doc)
        auxpass = any(t.dep_ == 'auxpass' for t in doc)
        passive_count += 1 if (nsubjpass and auxpass) else 0
    passive_ratio = (passive_count / len(sents)) if sents else 0.0

    # Connectives frequency (simple set)
    connectors = {
        'however', 'therefore', 'moreover', 'nonetheless', 'in addition',
        'besides', 'additionally', 'in particular', 'furthermore',
        'nevertheless'
    }
    conn_hits = 0
    for s in sents:
        s_l = s.lower()
        conn_hits += sum(
            1 for c in connectors
            if c in s_l
        )
    total_tokens = len(words)
    conn_freq = (conn_hits / total_tokens) if total_tokens else 0.0

    # Rare word ratio using Zipf frequency
    rare = [
        w for w in words
        if zipf_frequency(w, 'en') < 3.0
    ]
    rare_ratio = (len(rare) / len(words)) if words else 0.0

    return {
        'avg_sentence_length': round(avg_len, 2),
        'ttr': round(ttr, 3),
        'passive_ratio': round(passive_ratio, 3),
        'connectives_freq': round(conn_freq, 3),
        'rare_ratio': round(rare_ratio, 3),
        'num_sentences': len(sents),
        'num_words': len(words),
    }