from flask import Flask, render_template, request, jsonify
import os
import nltk
from utils.nlp_pipeline import (
    preprocess_text,
    analyze_syntax,
    synonym_rewrite,
    restructure_sentences,
    adjust_style,
    correct_grammar,
    optimize_statistics,
    generate_report,
)

# Ensure NLTK data is available
NLTK_PACKAGES = ['punkt', 'punkt_tab', 'wordnet', 'omw-1.4']
for pkg in NLTK_PACKAGES:
    try:
        path = (
            f'tokenizers/{pkg}' if pkg in {'punkt', 'punkt_tab'}
            else f'corpora/{pkg}'
        )
        nltk.data.find(path)
    except LookupError:
        nltk.download(pkg, quiet=True)

app = Flask(
    __name__,
    static_url_path='/static',
    static_folder='static',
    template_folder='templates',
)

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/process', methods=['POST'])
def process_text():
    data = request.get_json(force=True)
    text = data.get('text', '')
    if not text.strip():
        return jsonify({
            'error': 'Empty input',
            'rewritten_text': '',
            'report': {}
        }), 400

    sents, tokens, meta = preprocess_text(text)
    analyzed = analyze_syntax(sents, meta)
    replaced = synonym_rewrite(analyzed)
    restructured = restructure_sentences(replaced)
    styled = adjust_style(restructured)
    corrected = correct_grammar(styled)
    optimized = optimize_statistics(corrected)
    report = generate_report(optimized)

    return jsonify({
        'rewritten_text': optimized,
        'report': report
    })


if __name__ == '__main__':
    # Allow override via env vars
    host = os.environ.get('HOST', '127.0.0.1')
    port = int(os.environ.get('PORT', '5000'))
    app.run(debug=True, host=host, port=port)