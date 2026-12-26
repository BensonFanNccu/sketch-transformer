// 產生 PPT 的內容；完整流程請用 python -m report.make
const fs = require('fs'), path = require('path'), pptxgen = require('pptxgenjs');
const ROOT = path.resolve(__dirname, '..'), OUT = process.argv[2];
const img = n => path.join(__dirname, 'img', n + '.png');
const ratio = n => { const b = fs.readFileSync(img(n)); return b.readUInt32BE(20) / b.readUInt32BE(16); };   // 高 / 寬
const json = n => JSON.parse(fs.readFileSync(path.join(ROOT, 'results', n), 'utf8'));
const NOTES = fs.readFileSync(path.join(__dirname, 'notes.txt'), 'utf8').replace(/\r/g, '').split('\n===\n').map(s => s.trim());
const gen = json('eval_gen.json').results, lik = json('eval_lik.json'), info = json('figure_info.json');
const fail = w => 100 * (1 - gen[w].judge_acc);

const p = new pptxgen(), F = 'Microsoft JhengHei', TITLE = '進階創新科技技術期末報告';
p.layout = 'LAYOUT_WIDE'; p.theme = { headFontFace: F, bodyFontFace: F }; p.title = TITLE;
// 顏色都用主題色，實際色碼寫在 finalize.py
const C = p.SchemeColor, NAVY = C.text1, INK = C.background1, PANEL = C.text2, MUTE = C.background2, AMB = C.accent1;
const bg = { path: img('bg') };
const titleBox = o => ({ placeholder: { options: { name: 'title', type: 'title', bold: true, color: INK, align: 'left', valign: 'middle', margin: 0, ...o }, text: '' } });
p.defineSlideMaster({ title: 'COVER', background: bg, objects: [titleBox({ x: .8, y: 1.0, w: 11.7, h: 1.2, fontSize: 48 })] });
p.defineSlideMaster({ title: 'CONTENT', background: bg, objects: [titleBox({ x: .6, y: .4, w: 12.1, h: .85, fontSize: 36 })], slideNumber: { x: 12.3, y: 7.0, w: .5, h: .3, fontSize: 12, color: MUTE, align: 'right' } });

let count = 0;
const slide = (section, title, master = 'CONTENT') => {
  const s = p.addSlide({ masterName: master, sectionTitle: section });
  s.addText(title, { placeholder: 'title' }); s.addNotes(NOTES[count++]); return s;
};
const text = (s, t, x, y, w, h, o = {}) => s.addText(t, { isTextBox: true, margin: 0, x, y, w, h, color: INK, fontSize: 20, valign: 'middle', ...o });
const box = (s, x, y, w, h, o = {}) => s.addShape(p.ShapeType.roundRect, { x, y, w, h, rectRadius: .08, fill: { color: o.fill || PANEL }, line: { color: o.hot ? AMB : C.accent4, width: o.hot ? 2 : 1 }, objectName: 'panel' });
const block = (s, t, x, y, w, h, o = {}) => { box(s, x, y, w, h, o); text(s, t, x + .1, y, w - .2, h, { align: 'center', color: o.hot ? AMB : INK, ...o.text }); };
const arrow = (s, x1, y1, x2, y2) => s.addShape(p.ShapeType.line, { x: x1, y: Math.min(y1, y2), w: x2 - x1, h: Math.abs(y2 - y1), flipV: y2 < y1, line: { color: MUTE, width: 2, endArrowType: 'triangle' }, objectName: 'arrow' });
const pic = (s, n, x, y, w, alt) => s.addImage({ path: img(n), x, y, w, h: w * ratio(n), altText: alt });
const picFit = (s, n, x, y, w, h, alt) => { const r = ratio(n), ww = Math.min(w, h / r); pic(s, n, x + (w - ww) / 2, y + (h - ww * r) / 2, ww, alt); };
const M = (t, o = {}) => ({ text: t, options: { fontFace: 'Cambria Math', italic: true, ...o } });
const sub = t => M(t, { italic: false, subscript: true });
const FORMULA = [M('ℓ = ℓ'), sub('無類別'), M(' + w · ( ℓ'), sub('有類別'), M(' − ℓ'), sub('無類別'), M(' )')];
['開場', '資料', '模型', 'Guidance', '結果', '結論'].forEach(t => p.addSection({ title: t }));

{ const s = slide('開場', TITLE, 'COVER'); pic(s, 'cover', .8, 3.5, 11.7, '模型畫的飛機、直升機、潛水艇、機車與大砲'); }

{ const s = slide('開場', '一個 Transformer，會畫圖也會猜圖');
  [['指定類別畫圖', 'P(x | y)', 'cond'], ['自由畫圖', 'P(x)', 'uncond'], ['看圖猜類別', 'P(y | x)', 'disc']].forEach(([a, f, n], i) => {
    const x = .6 + i * 4.12; box(s, x, 1.7, 3.88, 4.6, { hot: i == 0 });
    picFit(s, n, x + .6, 1.95, 2.68, 2.3, a);
    text(s, a, x, 4.45, 3.88, .6, { align: 'center', fontSize: 26, bold: true, color: i ? INK : AMB });
    text(s, [M(f)], x, 5.15, 3.88, .7, { align: 'center', fontSize: 30 }); }); }

{ const s = slide('開場', 'Related Work');
  [['Sketch-RNN', '2017', '用 RNN 一筆一筆畫圖'], ['SketchGPT', '2024', '用 GPT 架構畫圖與辨識'], ['Classifier-Free Guidance', '2022', '讓生成結果更符合條件']].forEach(([a, y, d], i) => {
    const t = 1.7 + i * 1.6; box(s, .6, t, 5.7, 1.35);
    text(s, [{ text: a, options: { bold: true } }, { text: '  ' + y, options: { color: MUTE, fontSize: 18 } }], .9, t + .15, 5.2, .5, { fontSize: 23 });
    text(s, d, .9, t + .7, 5.2, .45, { color: MUTE }); });
  arrow(s, 6.4, 3.95, 7.05, 3.95);
  box(s, 7.15, 1.7, 5.55, 4.55, { hot: true });
  text(s, '這個專題', 7.5, 1.95, 4.9, .6, { fontSize: 26, bold: true, color: AMB });
  ['把 guidance 帶進筆畫生成', '畫圖和猜圖共用一個模型', '為筆畫設計三段式輸出'].forEach((t, i) => {
    s.addShape(p.ShapeType.ellipse, { x: 7.5, y: 2.95 + i * 1.02, w: .5, h: .5, fill: { color: AMB }, objectName: 'num' });
    text(s, String(i + 1), 7.5, 2.95 + i * 1.02, .5, .5, { align: 'center', bold: true, color: NAVY });
    text(s, t, 8.2, 2.95 + i * 1.02, 4.4, .5, { fontSize: 22 }); }); }

{ const s = slide('資料', 'Google Quick, Draw! Dataset');
  text(s, '線上遊戲：看題目畫圖，讓 AI 猜', .6, 1.45, 6, .5, { fontSize: 22, color: MUTE });
  [['5,000 萬', '張真人手繪草圖'], ['345', '個類別'], ['20 秒', '內要畫完一張']].forEach(([a, b], i) => {
    const y = 2.25 + i * 1.12; text(s, a, .6, y, 2.95, .9, { fontSize: 40, bold: true, color: AMB }); text(s, b, 3.65, y, 3, .9, { fontSize: 22 }); });
  block(s, '這次使用 5 類機械，共 31.5 萬張', .6, 5.85, 5.7, .75, { hot: true, text: { bold: true } });
  picFit(s, 'dataset', 6.9, 1.4, 5.8, 5.2, '五個類別的真人草圖');
  text(s, '資料：Google，CC BY 4.0', 6.9, 6.72, 5.3, .3, { fontSize: 12, color: MUTE, align: 'right' }); }

{ const s = slide('資料', '一張草圖，就是一串筆的動作');
  picFit(s, 'encode', .6, 1.7, 6.0, 4.7, '標出每一步順序的潛水艇草圖');
  const H = t => ({ text: t, options: { bold: true, color: AMB, fill: { color: PANEL } } }), D = r => r.map(t => ({ text: String(t), options: { color: INK } }));
  s.addTable([['步', '動作', 'Δx', 'Δy'].map(H), D([1, '移動', -27, -5]), D([2, '畫線', 19, -4]), D([3, '畫線', 18, -2]), D(['…', '…', '…', '…']), D([54, '結束', '', ''])],
    { x: 7.2, y: 2.0, w: 5.5, colW: [1, 2.1, 1.2, 1.2], rowH: .66, fontSize: 22, border: { type: 'solid', pt: .75, color: C.accent4 }, valign: 'middle', align: 'center' }); }

{ const s = slide('模型', '模型：GPT 預測下一個字，我預測下一步');
  const T = { text: { fontSize: 22 } };
  block(s, '類別', .6, 1.8, 2.7, .95, { hot: true, ...T }); block(s, '過去的動作\n與筆尖座標', .6, 3.15, 2.7, 1.3, { hot: true, ...T }); block(s, '順序', .6, 4.85, 2.7, .95, T);
  arrow(s, 3.4, 3.8, 4.1, 3.8);
  box(s, 4.2, 1.8, 4.2, 4.0); block(s, 'Masked\nself-attention', 4.55, 2.1, 3.5, 1.35, { fill: NAVY, ...T }); block(s, 'Feed-forward', 4.55, 3.75, 3.5, .95, { fill: NAVY, ...T });
  text(s, '× 6 層', 4.2, 4.9, 4.2, .6, { align: 'center', fontSize: 24, bold: true });
  arrow(s, 8.5, 3.8, 9.2, 3.8);
  ['1. 動作', '2. Δx', '3. Δy'].forEach((t, i) => block(s, t, 9.3, 1.8 + i * 1.53, 3.4, .94, { hot: true, text: { fontSize: 24 } }));
  text(s, [{ text: '橘色', options: { color: AMB, bold: true } }, { text: '是為了畫草圖而加的設計' }], .6, 6.2, 12.1, .5, { fontSize: 22 }); }

{ const s = slide('Guidance', '問題：指定了類別，卻畫成別的東西');
  text(s, fail('1').toFixed(1) + '%', .6, 2.0, 4.0, 1.6, { fontSize: 80, bold: true, color: AMB });
  text(s, '的圖認不出是\n指定的類別', .6, 3.7, 4.0, 1.1, { fontSize: 26, valign: 'top' });
  info.wrong.forEach(([want, got], i) => { const x = 5.0 + i * 2.63; box(s, x, 1.8, 2.45, 3.9);
    const w = 2.05, r = ratio('wrong'); s.addImage({ path: img('wrong'), x: x + .2, y: 2.0, w: w * 3, h: w * 3 * r, sizing: { type: 'crop', x: w * i, y: 0, w, h: w * 3 * r }, altText: `指定${want}，看起來像${got}` });
    text(s, '指定：' + want, x + .1, 4.3, 2.25, .5, { align: 'center', fontSize: 21 }); text(s, '像：' + got, x + .1, 4.9, 2.25, .5, { align: 'center', fontSize: 21, color: AMB, bold: true }); });
  text(s, '類別只在開頭給一次，不一定能影響後面的每一步', .6, 6.15, 12.1, .55, { fontSize: 23 }); }

{ const s = slide('Guidance', '解法：每一步都比較「有類別」和「無類別」');
  const T = { text: { fontSize: 22 } };
  block(s, '有類別', .6, 1.9, 2.4, 1, T); block(s, '無類別', .6, 3.5, 2.4, 1, T);
  block(s, '同一個\nTransformer', 3.85, 1.9, 2.7, 2.6, { text: { fontSize: 24, bold: true } });
  block(s, [M('ℓ', { fontSize: 32 }), sub('有類別')], 7.4, 1.9, 1.9, 1, { text: { fontSize: 26 } }); block(s, [M('ℓ', { fontSize: 32 }), sub('無類別')], 7.4, 3.5, 1.9, 1, { text: { fontSize: 26 } });
  [2.4, 4].forEach(y => { arrow(s, 3.1, y, 3.75, y); arrow(s, 6.65, y, 7.3, y); });
  arrow(s, 9.4, 2.4, 10.0, 2.95); arrow(s, 9.4, 4, 10.0, 3.45);
  block(s, '差距\n× w', 10.1, 2.45, 2.6, 1.5, { hot: true, text: { fontSize: 28, bold: true } });
  box(s, .6, 5.15, 12.1, 1.3, { hot: true }); text(s, FORMULA, .6, 5.15, 12.1, 1.3, { align: 'center', fontSize: 38 }); }

{ const s = slide('Guidance', 'w：要把「類別的影響」放大幾倍');
  [['0', '不看類別'], ['1', '原本的模型'], ['2', '加強類別'], ['4', '太強，變化變少']].forEach(([w, d], i) => {
    const x = .6 + i * 3.07, hot = w == '2'; box(s, x, 1.55, 2.88, 4.75, { hot });
    text(s, 'w = ' + w, x, 1.65, 2.88, .6, { align: 'center', fontSize: 28, bold: true, color: hot ? AMB : INK });
    picFit(s, 'w' + w, x + .3, 2.3, 2.28, 3.25, `指定直升機，w = ${w} 的三張結果`);
    text(s, d, x, 5.65, 2.88, .5, { align: 'center', fontSize: 21, color: hot ? AMB : MUTE }); });
  text(s, '四組都指定畫「直升機」，圖沒有挑選過', .6, 6.5, 11.5, .45, { fontSize: 18, color: MUTE }); }

{ const s = slide('Guidance', '演算法：用 Guidance 畫一張圖');
  const V = t => ({ text: t }), mono = { fontFace: 'Cambria Math', fontSize: 24 }, L = (y, ind, code, why, hot) => {
    text(s, code, .95 + ind * .55, y, 7.2 - ind * .55, .58, { ...mono, color: hot ? AMB : INK, bold: !!hot }); if (why) text(s, why, 8.3, y, 4.2, .58, { fontSize: 20, color: hot ? AMB : MUTE }); };
  box(s, .6, 1.5, 12.1, 5.2);
  L(1.65, 0, '輸入：類別 y、放大倍數 w、溫度 T');
  L(2.25, 0, 'x ← 空白草圖');
  L(2.85, 0, '重複，直到抽到「結束」：');
  L(3.45, 1, [V('ℓ'), sub('有類別'), V(' ← Transformer(x, y)')], '看得到類別的預測');
  L(4.05, 1, [V('ℓ'), sub('無類別'), V(' ← Transformer(x, 無類別)')], '看不到類別的預測');
  L(4.65, 1, [V('ℓ ← ℓ'), sub('無類別'), V(' + w · ( ℓ'), sub('有類別'), V(' − ℓ'), sub('無類別'), V(' )')], '放大類別帶來的影響', true);
  L(5.25, 1, [{ text: '下一步 ~ softmax(ℓ / T)' }], '抽出動作、Δx、Δy');
  L(5.85, 1, [{ text: 'x ← x + 下一步' }], '畫上去'); }

const chart = o => ({ catAxisLabelColor: INK, valAxisLabelColor: MUTE, catAxisLabelFontFace: '+mn-lt', valAxisLabelFontFace: '+mn-lt', catAxisLabelFontSize: 16, valAxisLabelFontSize: 14, dataLabelFontFace: '+mn-lt', dataLabelFontSize: 18, dataLabelColor: INK, legendFontFace: '+mn-lt', legendColor: INK, legendFontSize: 16, valGridLine: { color: '2C5A8C', size: .5 }, catGridLine: { style: 'none' }, valAxisLineShow: false, ...o });
{ const s = slide('模型', '訓練與計算量');
  const log = fs.readFileSync(path.join(ROOT, 'results', 'train_log_main.jsonl'), 'utf8').trim().split('\n').map(JSON.parse), lab = log.map(r => String(r.step / 1000));
  s.addChart(p.charts.LINE, [{ name: 'Validation loss', labels: lab, values: log.map(r => r.val) }, { name: 'Training loss', labels: lab, values: log.map(r => r.train) }], chart({ x: .5, y: 1.4, w: 7.4, h: 5.3, chartColors: ['FFB547', '7FA9D6'], lineSize: 3.5, lineDataSymbol: 'none', showLegend: true, legendPos: 't', valAxisMinVal: 5, valAxisMaxVal: 6.6, valAxisLabelFormatCode: '0.0', showCatAxisTitle: true, catAxisTitle: '訓練步數（千步）', catAxisTitleColor: MUTE, catAxisTitleFontSize: 16, catAxisTitleFontFace: '+mn-lt', catAxisLabelFrequency: 4, altText: '訓練與 validation loss 曲線' }));
  [['306 萬', '個參數'], ['0.6 GFLOPs', '處理一張圖'], ['19 分鐘', '用筆電 RTX 4060 訓練']].forEach(([a, b], i) => { const y = 1.7 + i * 1.6; text(s, a, 8.5, y, 4.2, .75, { fontSize: 38, bold: true, color: AMB }); text(s, b, 8.5, y + .75, 4.2, .45, { fontSize: 20 }); }); }

{ const s = slide('結果', `結果：畫錯的比例從 ${fail('1').toFixed(1)}% 降到 ${fail('2').toFixed(1)}%`);
  const W = ['1', '1.5', '2', '3', '4'], B = '7FA9D6', A = 'FFB547';
  [['畫錯類別的比例', W.map(w => 'w=' + w), W.map(w => +fail(w).toFixed(1)), '0.0"%"', 9.5, [B, B, A, B, B]],
   ['只看前面幾成筆畫的猜圖正確率', ['10%', '25%', '50%', '75%', '100%'], Object.values(lik.acc).map(v => +(100 * v).toFixed(1)), '0"%"', 115, [B, B, B, B, A]]].forEach(([t, l, v, f, max, col], i) => {
    const x = .6 + i * 6.15; box(s, x, 1.55, 5.95, 5.1); text(s, t, x + .3, 1.7, 5.4, .5, { fontSize: 22, bold: true });
    s.addChart(p.charts.BAR, [{ name: t, labels: l, values: v }], chart({ x: x + .15, y: 2.3, w: 5.65, h: 4.2, barDir: 'col', chartColors: col, barGapWidthPct: 55, showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: f, valAxisHidden: true, valGridLine: { style: 'none' }, valAxisMinVal: 0, valAxisMaxVal: max, altText: t })); }); }

{ const s = slide('結果', 'Live Demo'); picFit(s, 'demo', .6, 1.35, 12.1, 5.55, 'Demo 畫面：左邊模型畫圖，右邊模型猜圖'); }

{ const s = slide('結論', '結論與未來應用');
  ['一個小模型，同時學會畫圖與猜圖', 'Guidance 讓模型在每一步都記得要畫什麼'].forEach((t, i) => { const y = 1.45 + i * .68;
    s.addShape(p.ShapeType.ellipse, { x: .6, y: y + .16, w: .2, h: .2, fill: { color: AMB }, objectName: 'dot' }); text(s, t, 1.0, y, 11.5, .52, { fontSize: 25 }); });
  text(s, '能寫成「一步一步動作」的事，都有機會用同樣的方法生成', .6, 3.0, 12.1, .6, { fontSize: 25, bold: true, color: AMB });
  [['pencil', '共同創作', '人畫幾筆，AI 接著完成'], ['book', '互動教學', '示範寫字與畫圖的筆順'], ['drill', '機器動作', '規劃雕刻機、機械手臂的路徑']].forEach(([n, a, b], i) => { const x = .6 + i * 4.12; box(s, x, 3.85, 3.88, 2.85);
    picFit(s, n, x + 1.24, 4.0, 1.4, 1.2, a); text(s, a, x, 5.3, 3.88, .55, { align: 'center', fontSize: 25, bold: true }); text(s, b, x + .1, 5.9, 3.68, .5, { align: 'center', fontSize: 18, color: MUTE }); }); }

if (count !== NOTES.length) throw new Error(`投影片 ${count} 頁，講稿 ${NOTES.length} 段`);
p.writeFile({ fileName: OUT }).then(() => console.log('slides:', count));
