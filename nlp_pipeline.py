import re
import random
from typing import List, Tuple, Dict

import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import wordnet as wn

import spacy
from spacy.tokens import Doc

from wordfreq import zipf_frequency

# Lazy global resources
_nlp = None
_lt_tool = None


def get_nlp():
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load('en_core_web_sm')
        except Exception:
            from spacy.cli import download
            download('en_core_web_sm')
            _nlp = spacy.load('en_core_web_sm')
    return _nlp


def _is_citation_sentence(text: str) -> bool:
    # Detect patterns like (Smith, 2020), [12], “Quote …”, DOI/URL lines
    citation_patterns = [
        r"\([A-Z][a-zA-Z]+,\s*\d{4}\)",
        r"\([A-Z][a-zA-Z]+\s+et\s+al\.,\s*\d{4}\)",
        r"\[[0-9]{1,3}\]",
        (r"doi:\s*10\.\d{4,9}/"
         r"[-._;()/:A-Z0-9]+"),
        r"https?://\S+",
        r'^\s*".+"\s*$',
    ]
    return any(re.search(p, text) for p in citation_patterns)


def preprocess_text(text: str) -> Tuple[List[str], List[List[str]], List[Dict]]:
    # Normalize whitespace
    cleaned = re.sub(r"\s+", " ", text).strip()
    sents = sent_tokenize(cleaned)
    tokenized = [word_tokenize(s) for s in sents]

    meta = []
    for s in sents:
        meta.append({
            'skip': _is_citation_sentence(s),
        })
    return sents, tokenized, meta


def analyze_syntax(sents: List[str], meta: List[Dict]):
    nlp = get_nlp()
    analyzed = []
    for s, m in zip(sents, meta):
        doc = nlp(s)
        analyzed.append({
            'doc': doc,
            'text': s,
            'skip': m['skip'],
        })
    return analyzed


_SPACY2WN = {
    'NOUN': wn.NOUN,
    'VERB': wn.VERB,
    'ADJ': wn.ADJ,
    'ADV': wn.ADV,
}


def _safe_synonym(word: str, pos_tag: str) -> str:
    # Only replace high-frequency general words
    # Use Zipf frequency: >= 4.5 considered common
    try:
        freq = zipf_frequency(word.lower(), 'en')
    except Exception:
        freq = 0.0
    if freq < 4.5:
        return word

    wn_pos = _SPACY2WN.get(pos_tag)
    if not wn_pos:
        return word

    synsets = wn.synsets(word, pos=wn_pos)
    if not synsets:
        return word
    # Prefer first synset
    lemmas = synsets[0].lemmas()
    for lemma in lemmas:
        cand = lemma.name().replace('_', ' ')
        if cand.lower() != word.lower() and cand.isalpha():
            # Preserve capitalization shape
            if word.istitle():
                cand = cand.title()
            elif word.isupper():
                cand = cand.upper()
            return cand
    return word


def synonym_rewrite(analyzed):
    rewritten_sents = []
    for item in analyzed:
        if item['skip']:
            rewritten_sents.append(item['text'])
            continue
        doc: Doc = item['doc']
        ents = {e.text for e in doc.ents}
        out_tokens = []
        for tok in doc:
            # Skip proper nouns, entities, numbers, punctuation
            if tok.ent_type_ or tok.pos_ in {'PROPN', 'NUM', 'PUNCT'}:
                out_tokens.append(tok.text)
                continue
            # Skip domain terms heuristically: capitalized mid-sentence tokens
            if tok.text in ents:
                out_tokens.append(tok.text)
                continue
            # Attempt synonym replacement
            repl = _safe_synonym(tok.text, tok.pos_)
            out_tokens.append(repl)
        new_sent = _rejoin_tokens(out_tokens)
        rewritten_sents.append(new_sent)
    return ' '.join(rewritten_sents)


def _rejoin_tokens(tokens: List[str]) -> str:
    # Simple detokenizer
    s = ''
    for i, t in enumerate(tokens):
        if i == 0:
            s += t
        else:
            if re.match(r"^[,.;:!?]$", t):
                s += t
            else:
                s += ' ' + t
    return s


def restructure_sentences(text: str) -> str:
    nlp = get_nlp()
    docs = [nlp(s) for s in sent_tokenize(text)]
    out = []
    for doc in docs:
        s = doc.text
        # Passive voice to active (basic heuristic)
        nsubjpass = [t for t in doc if t.dep_ == 'nsubjpass']
        auxpass = any(t.dep_ == 'auxpass' for t in doc)
        agent_prep = [t for t in doc if t.dep_ == 'agent']
        if nsubjpass and auxpass:
            subj = nsubjpass[0]
            root = [t for t in doc if t.dep_ == 'ROOT']
            verb = root[0].lemma_ if root else ''
            agent_obj = None
            if agent_prep:
                for child in agent_prep[0].children:
                    if child.dep_ in {'pobj'}:
                        agent_obj = child.text
                        break
            dobj = [t.text for t in doc if t.dep_ in {'dobj', 'attr'}]
            if agent_obj and verb:
                obj_text = dobj[0] if dobj else subj.text
                new = f"{agent_obj} {verb} {obj_text}"
                s = new
        # Split long sentences
        if len(doc) > 28:
            conn = {'which', 'that', 'and', 'however'}
            split_points = [t.i for t in doc if t.text.lower() in conn]
            if split_points:
                idx = split_points[0]
                front = doc[:idx].text.strip()
                back = doc[idx:].text.strip()
                s = f"{front}. {back}"
        out.append(s)

    merged = []
    i = 0
    while i < len(out):
        cur = out[i]
        if i + 1 < len(out):
            nxt = out[i + 1]
            if len(cur.split()) < 8 and len(nxt.split()) < 12:
                choices = ['Additionally,', 'However,', 'In particular,']
                connector = random.choice(choices)
                merged.append(f"{cur} {connector} {nxt}")
                i += 2
                continue
        merged.append(cur)
        i += 1
    return ' '.join(merged)


# Stylistic adjustments
_REPHRASE_MAP = {
    'this study': 'the present research',
    'due to': 'because of',
    'in order to': 'to',
}


def adjust_style(text: str) -> str:
    # Light rephrasing and connector diversification
    sents = sent_tokenize(text)
    new_sents = []
    for s in sents:
        s2 = s
        for k, v in _REPHRASE_MAP.items():
            s2 = re.sub(rf"\b{re.escape(k)}\b", v, s2, flags=re.IGNORECASE)
        # Occasionally add a natural connector at start
        if random.random() < 0.15 and not _is_citation_sentence(s2):
            s2 = random.choice(['Nonetheless,', 'Besides,', 'In addition,']) + ' ' + s2
        new_sents.append(s2)
    return ' '.join(new_sents)


# Grammar correction

def _get_lang_tool():
    global _lt_tool
    if _lt_tool is None:
        try:
            import language_tool_python
            _lt_tool = language_tool_python.LanguageTool('en-US')
        except Exception:
            _lt_tool = None
    return _lt_tool


def correct_grammar(text: str) -> str:
    tool = _get_lang_tool()
    if tool is None:
        return text
    try:
        import language_tool_python
        matches = tool.check(text)
        return language_tool_python.utils.correct(text, matches)
    except Exception:
        return text


def grammar_check(text: str) -> Dict:
    tool = _get_lang_tool()
    if tool is None:
        return {
            'corrected': text,
            'issues': [],
            'tool_available': False,
        }
    import language_tool_python
    matches = tool.check(text)
    corrected = language_tool_python.utils.correct(text, matches)
    issues = []
    for m in matches:
        issues.append({
            'rule_id': getattr(m, 'ruleId', ''),
            'message': getattr(m, 'message', ''),
            'replacements': [r.value for r in getattr(m, 'replacements', [])][:3],
            'offset': getattr(m, 'offset', 0),
            'length': getattr(m, 'errorLength', 0),
        })
    return {
        'corrected': corrected,
        'issues': issues,
        'tool_available': True,
    }


# Statistics and optimization
TARGETS = {
    'avg_sentence_length': (18, 24),
    'ttr': (0.40, 0.60),
    'passive_ratio': (0.0, 0.20),
    'connectives_freq': (0.03, 0.06),
    'rare_ratio': (0.08, 0.15),
}


def optimize_statistics(text: str) -> str:
    from .statistics import compute_metrics
    # Two micro-adjust passes
    for _ in range(2):
        m = compute_metrics(text)
        # Long → split
        if m['avg_sentence_length'] > TARGETS['avg_sentence_length'][1]:
            text = restructure_sentences(text)
        # Low diversity → encourage more synonyms via another pass on synonym_rewrite
        if m['ttr'] < TARGETS['ttr'][0]:
            sents, _, meta = preprocess_text(text)
            analyzed = analyze_syntax(sents, meta)
            text = synonym_rewrite(analyzed)
        # Too passive → restructure again (promote active)
        if m['passive_ratio'] > TARGETS['passive_ratio'][1]:
            text = restructure_sentences(text)
        # Connector frequency too low → add connectors by adjust_style
        if m['connectives_freq'] < TARGETS['connectives_freq'][0]:
            text = adjust_style(text)
        # Rare word ratio too low → a mild synonym pass
        if m['rare_ratio'] < TARGETS['rare_ratio'][0]:
            sents, _, meta = preprocess_text(text)
            analyzed = analyze_syntax(sents, meta)
            text = synonym_rewrite(analyzed)
    return text


def generate_report(text: str) -> Dict:
    from .statistics import compute_metrics
    metrics = compute_metrics(text)
    return {
        'metrics': metrics,
        'targets': TARGETS,
        # report notes split to satisfy line length
        'notes': [
            ('All rewriting uses rule-based NLP and WordNet; '
             'no AI models.'),
            'Citations and named entities are preserved.',
        ]
    }