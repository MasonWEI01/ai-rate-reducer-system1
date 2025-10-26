const inputEl = document.getElementById('inputText');
const outputEl = document.getElementById('outputText');
const reportEl = document.getElementById('report');
const statusEl = document.getElementById('status');
const processBtn = document.getElementById('processBtn');
const copyBtn = document.getElementById('copyBtn');


processBtn.addEventListener('click', async () => {
  const text = inputEl.value.trim();
  if (!text) {
    statusEl.textContent = '请输入文本 / Please paste text';
    return;
  }
  statusEl.textContent = 'Processing… (rule-based NLP)';
  outputEl.value = '';
  reportEl.textContent = '';

  try {
    const res = await fetch('/process', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    const data = await res.json();
    if (!res.ok) {
      statusEl.textContent = data.error || '处理失败';
      return;
    }
    outputEl.value = data.rewritten_text || '';
    const m = data.report?.metrics || {};
    const t = data.report?.targets || {};
    const notes = data.report?.notes || [];
    const reportStr = [
      `avg_sentence_length: ${m.avg_sentence_length} (target ${t.avg_sentence_length})`,
      `ttr (lexical diversity): ${m.ttr} (target ${t.ttr})`,
      `passive_ratio: ${m.passive_ratio} (target ${t.passive_ratio})`,
      `connectives_freq: ${m.connectives_freq} (target ${t.connectives_freq})`,
      `rare_ratio: ${m.rare_ratio} (target ${t.rare_ratio})`,
      `sentences: ${m.num_sentences}, words: ${m.num_words}`,
      '',
      ...notes
    ].join('\n');
    reportEl.textContent = reportStr;
    statusEl.textContent = '完成 / Done';
  } catch (e) {
    console.error(e);
    statusEl.textContent = '网络错误 / Network error';
  }
});

copyBtn.addEventListener('click', async () => {
  const text = outputEl.value;
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    statusEl.textContent = '已复制 / Copied';
  } catch {
    statusEl.textContent = '复制失败';
  }
});