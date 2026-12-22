// 核對小地圖的解碼：node check.js。印出每種編碼的預設與「試試看」步驟，再用隨機基因檢查不會出錯。
const fs = require('fs');
eval(fs.readFileSync(__dirname + '/decoders.js', 'utf8') + `;globalThis.X={judge,reach,RC2,decodeSensor,decodePriority,decodeAbbas,decodeKim,decodeXu,decodeNaresh,decodeKaba,missing,D,RC,BS}`);
const rc = f => /Kim|Kaba/.test(f) ? X.RC2 : X.RC;
const show = (n, g) => { console.log('\n## ' + n + ' ' + JSON.stringify(g)); for (const s of (/Sensor|Priority/.test(n)?X[n](g):X.judge(X[n](g), rc(n)))) console.log('-', s.h, '|', s.d, '|', JSON.stringify(s.lv), JSON.stringify(s.links || [])); };
show('decodeSensor', { l: [2, 1, 0, 2], p: [9, 5, 7, 6] });   show('decodeSensor', { l: [2, 1, 0, 1], p: [9, 5, 7, 6] });
show('decodePriority', { a: [2, 9, 1, 3], b: [8, 5, 5, 2] }); show('decodePriority', { a: [2, 9, 1, 3], b: [0, 5, 5, 9] });
show('decodeAbbas', { on: [1, 0, 0, 1], par: [4, -1, -1, 0] }); show('decodeAbbas', { on: [0, 0, 0, 1], par: [4, -1, -1, 0] });
show('decodeKim', { s: [0, 1, 1, 1], r: [1, 0, 0, 0] });      show('decodeKim', { s: [0, 1, 1, 1], r: [0, 0, 0, 0] });
show('decodeXu', { on: [1, 1, 0, 1] });                       show('decodeXu', { on: [0, 0, 1, 1] });
show('decodeNaresh', { on: [1, 0, 1, 1], z: [2, -1, 1, 1], x: [.4, .5, .7, .9] }); show('decodeNaresh', { on: [1, 0, 1, 1], z: [2, -1, 1, 1], x: [.9, .5, .2, .9] });
show('decodeKaba', { e: [90, 60, 70, 100] });                 show('decodeKaba', { e: [30, 60, 70, 100] });
const r = n => Math.floor(Math.random() * n), v = f => [0, 1, 2, 3].map(f); let n = 0;
for (let k = 0; k < 20000; k++) for (const [f, g] of [['decodeSensor', { l: v(() => r(3)), p: v(() => r(10)) }], ['decodePriority', { a: v(() => r(10)), b: v(() => r(10)) }],
  ['decodeAbbas', { on: v(() => r(2)), par: v(() => r(6) - 1) }], ['decodeKim', { s: v(() => r(2)), r: v(() => r(2)) }], ['decodeXu', { on: v(() => r(2)) }],
  ['decodeNaresh', { on: v(() => r(2)), z: v(() => [-2, -1, 1, 2][r(4)]), x: v(() => [.1, .3, .5, .7, .9][r(5)]) }], ['decodeKaba', { e: v(() => 10 + 10 * r(10)) }]]) {
  const st = /Sensor|Priority/.test(f) ? X[f](g) : X.judge(X[f](g), rc(f)), z = st[st.length - 1]; n++;
  if (/可行/.test(z.h) && /：可行/.test(z.h) === (X.missing(z.lv).length > 0)) { const a = [0, 1, 2, 3].filter(s => z.lv[s] || (z.relay || []).includes(s)); if (X.missing(z.lv).length || X.reach(a, rc(f)).ok.length === a.length) { console.log('JUDGE BAD', f, JSON.stringify(g)); process.exit(1); } }
  const bad = st.some(s => /undefined|NaN/.test(s.h + s.d)) || (z.links || []).some(([a, b]) => a === b || (b !== X.BS && !z.lv[b] && f !== 'decodeKim'))
    || (f === 'decodePriority' && X.missing(z.lv).length) || (f === 'decodeKaba' && X.missing(z.lv).length)
    || (f === 'decodeAbbas' && z.links.some(([a, b]) => X.D(a, b) > X.RC || (b !== X.BS && X.D(b, X.BS) >= X.D(a, X.BS))));
  if (bad) { console.log('BAD', f, JSON.stringify(g), JSON.stringify(z)); process.exit(1); }
}
console.log('\n隨機檢查通過', n);
