/* 小地圖與七種解碼。每個 decode(genes) 回傳步驟：{h 標題, d 說明, lv 各 sensor 半徑等級, links, bad, relay, ch} */
const BS = 4, NAME = ['S1', 'S2', 'S3', 'S4', 'BS'];
const P = [[30, 22], [62, 20], [28, 54], [66, 58], [8, 8]];
const T = [[44, 20], [72, 34], [41, 61], [80, 62], [18, 32], [32, 40], [54, 44], [52, 10]];
const R = [0, 16, 26], SENSE = [0, 1, 3], RC = 52, RC2 = 45, E0 = [90, 60, 70, 100];
const ids = [0, 1, 2, 3], f1 = x => x.toFixed(1), f2 = x => x.toFixed(2);
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const D = (a, b) => dist(P[a], P[b]);
const pc = (a, b) => 1 + (D(a, b) / 30) ** 2;                       // 傳一包的耗電（格）
const sees = (s, l) => l ? T.map((t, i) => i).filter(i => dist(P[s], T[i]) <= R[l]) : [];
const tn = a => a.length ? a.map(i => 'T' + (i + 1)).join('、') : '沒有目標';
const sn = a => a.length ? a.map(i => NAME[i]).join('、') : '沒有';
const covered = lv => [...new Set(ids.flatMap(s => sees(s, lv[s])))].sort();
const missing = lv => T.map((t, i) => i).filter(t => !covered(lv).includes(t));
const DMAX = Math.max(...ids.map(s => D(s, BS))), DMIN = Math.min(...ids.map(s => D(s, BS))), EMAX = Math.max(...E0);
const desc = v => [...ids].sort((a, b) => v[b] - v[a]);

/* 你的路由規則：照順序，一顆一顆接到「還能傳最多包」的已連線節點 */
function greedyRoute(order, lv, steps) {
  const hop = {}, load = {}, rem = { [BS]: Infinity }, joined = [BS], links = [], lost = [];
  const cap = (s, p) => (E0[s] - SENSE[lv[s]]) / pc(s, p);
  for (const s of order) {
    const c = joined.map(p => ({ p, v: Math.min(cap(s, p), rem[p]) }));
    const best = c.reduce((a, b) => b.v > a.v ? b : a);
    if (best.v < 1) { lost.push(s); lv[s] = 0; continue; }
    hop[s] = best.p; joined.push(s);
    for (let n = s; n !== BS; n = hop[n]) load[n] = (load[n] || 0) + 1;
    for (const n of joined.slice(1)) rem[n] = Math.min(cap(n, hop[n]) - load[n], rem[hop[n]]);
    links.push([s, best.p]);
    steps.push({ h: `${NAME[s]} 接到 ${NAME[best.p]}`, lv: [...lv], links: [...links], hot: [s],
      d: c.map(x => `接 ${NAME[x.p]} 還能傳 ${Math.floor(x.v + 1e-9)} 包`).join('；') + `。選最多的 ${NAME[best.p]}。` });
  }
  return links;
}
function verdict(steps, lv, links) {
  const m = missing(lv);
  steps.push({ h: m.length ? '這個解不可行' : '完成', lv: [...lv], links, bad: m,
    d: m.length ? `${tn(m)} 沒人蓋到，fitness 會很低。` : `${T.length} 個目標都蓋到，開啟的 sensor 都連到 BS。` });
}

function decodeSensor(g) {
  const pr = ids.map(s => (E0[s] / EMAX + DMIN / D(s, BS)) * g.p[s] / 9), order = desc(pr), steps = [], lv = [0, 0, 0, 0], open = [];
  steps.push({ h: '用優先基因排隊', lv: [...lv], d: `（電量分數＋離 BS 近的分數）× 基因 ÷ 9：${ids.map(s => `${NAME[s]} ${f2(pr[s])}`).join('、')}。順序是 ${order.map(s => NAME[s]).join(' → ')}。` });
  for (const s of order) {
    const add = sees(s, g.l[s]).filter(t => missing(lv).includes(t));
    if (add.length) { lv[s] = g.l[s]; open.push(s); }
    steps.push({ h: add.length ? `開 ${NAME[s]}，等級 ${g.l[s]}` : `跳過 ${NAME[s]}`, lv: [...lv], hot: [s],
      d: add.length ? `等級照基因寫的 ${g.l[s]}，新蓋到 ${tn(add)}。` : g.l[s] ? `基因寫等級 ${g.l[s]}，但沒有新蓋到的目標，所以不開。` : '基因寫等級 0，就是關閉。' });
  }
  const links = greedyRoute(open, lv, steps); verdict(steps, lv, links); return steps;
}

function decodePriority(g) {
  const a = ids.map(s => E0[s] / EMAX * (.5 + g.a[s] / 9)), b = ids.map(s => (E0[s] / EMAX + D(s, BS) / DMAX) * (.5 + g.b[s] / 9));
  const order = desc(a), steps = [], lv = [0, 0, 0, 0]; let open = [];
  steps.push({ h: '用開啟基因排隊', lv: [...lv], d: `電量分數 ×（0.5＋基因 ÷ 9）：${ids.map(s => `${NAME[s]} ${f2(a[s])}`).join('、')}。順序是 ${order.map(s => NAME[s]).join(' → ')}。` });
  for (const s of order) {
    const gain = [1, 2].map(l => sees(s, l).filter(t => missing(lv).includes(t)));
    const l = gain[1].length > gain[0].length ? 2 : 1, add = gain[l - 1];
    if (add.length) { lv[s] = l; open.push(s); }
    steps.push({ h: add.length ? `開 ${NAME[s]}，等級 ${l}` : `跳過 ${NAME[s]}`, lv: [...lv], hot: [s],
      d: `等級 1 新蓋 ${gain[0].length} 個，等級 2 新蓋 ${gain[1].length} 個。` + (add.length ? `選新蓋最多的最小等級，蓋到 ${tn(add)}。` : '沒有新增，所以不開。') });
  }
  const cut = [];
  for (const s of [...open].reverse()) {
    const rest = [...lv]; rest[s] = 0;
    if (sees(s, lv[s]).every(t => covered(rest).includes(t))) { lv[s] = 0; cut.push(s); }
  }
  open = open.filter(s => !cut.includes(s));
  steps.push({ h: '從隊伍尾端關掉多餘的', lv: [...lv], d: cut.length ? `${sn(cut)} 的目標別人都蓋得到，關掉。` : '沒有多餘的 sensor。' });
  const rt = open.sort((x, y) => b[y] - b[x]);
  steps.push({ h: '用路由基因重新排隊', lv: [...lv], d: `（電量分數＋離 BS 遠的分數）×（0.5＋基因 ÷ 9）：${rt.map(s => `${NAME[s]} ${f2(b[s])}`).join('、')}。先接 ${NAME[rt[0]]}。` });
  const links = greedyRoute(rt, lv, steps); verdict(steps, lv, links); return steps;
}

const parentsOf = s => [BS, ...ids].filter(p => p !== s && D(s, p) <= RC && (p === BS || D(p, BS) < D(s, BS)));
function decodeAbbas(g) {
  const on = g.on.map(Number), par = [...g.par], steps = [], lvOf = () => on.map(x => x ? 2 : 0), awake = () => ids.filter(s => on[s]);
  steps.push({ h: '第一列：誰醒著', lv: lvOf(), d: `值是 1 的醒著：${sn(awake())}。值是 0 的整欄跳過，父節點那格不看。` });
  const raw = awake().filter(s => par[s] >= 0).map(s => [s, par[s]]);
  steps.push({ h: '第二列：照抄父節點', lv: lvOf(), links: raw, d: awake().map(s => `${NAME[s]} → ${par[s] < 0 ? '沒寫' : NAME[par[s]]}`).join('，') + '。解碼器不用再挑路。' });
  const notes = [];
  for (const s of [...ids].sort((a, b) => D(b, BS) - D(a, BS))) {
    if (!on[s]) continue;
    const pp = parentsOf(s), live = p => p === BS || on[p];
    if (pp.includes(par[s]) && live(par[s])) continue;
    const byE = l => l.sort((x, y) => (y === BS ? 999 : E0[y]) - (x === BS ? 999 : E0[x]))[0];
    const ok = pp.filter(live);
    if (ok.length) { const p = byE(ok); notes.push(`${NAME[s]} 原本的父節點不能用，改接醒著的 ${NAME[p]}`); par[s] = p; }
    else { const p = byE(pp); on[p] = 1; par[s] = p; notes.push(`${NAME[s]} 前方的鄰居全在睡，叫醒 ${NAME[p]}`); }
  }
  const links = awake().map(s => [s, par[s]]);
  steps.push({ h: '檢查與修復', lv: lvOf(), links, d: notes.length ? notes.join('；') + '。' : '每個父節點都醒著、連得到、而且離 BS 更近，不用修。' });
  const load = {}; for (const [s] of links) for (let n = s, k = 0; n !== BS && k < 5; n = par[n], k++) load[n] = (load[n] || 0) + 1;
  const left = Math.min(...ids.map(s => E0[s] - (on[s] ? 3 + load[s] * pc(s, par[s]) : 0))) / 100, m = missing(lvOf()), o = m.length / T.length;
  steps.push({ h: '第一階段的評分', lv: lvOf(), links, bad: m, d: `成本 ＝ 0.5 × 沒蓋到的 target 比例 ${f2(o)} − 0.5 × 最低剩餘電量比例 ${f2(left)} ＝ ${f2(.5 * o - .5 * left)}，越小越好。沒蓋到只會扣分，解仍然算數。` });
  return steps;
}

function reach(active, rc = RC) {
  const seen = [BS], edges = [];
  for (let i = 0; i < seen.length; i++) for (const s of active) if (!seen.includes(s) && D(s, seen[i]) <= rc) { seen.push(s); edges.push([s, seen[i]]); }
  return { ok: seen.slice(1), edges };
}
/* 用同一把尺檢查論文方法的結果：固定的 4 個 target 都要蓋到，開啟的 sensor 都要連到 BS */
function judge(steps, rc = RC) {
  const z = steps[steps.length - 1], act = ids.filter(s => z.lv[s] || (z.relay || []).includes(s)), m = missing(z.lv), cut = act.filter(s => !reach(act, rc).ok.includes(s)), ok = !m.length && !cut.length;
  return [...steps, { ...z, h: ok ? '用你的題目檢查：可行' : '用你的題目檢查：不可行', bad: m, hot: cut,
    d: ok ? `${T.length} 個固定的 target 都蓋到，開啟的 sensor 都連得到 BS。` : [m.length ? `${tn(m)} 沒蓋到` : '', cut.length ? `${sn(cut)} 連不到 BS` : ''].filter(Boolean).join('；') + '，這一回合不能用。' }];
}
function decodeKim(g) {
  const se = ids.filter(s => +g.s[s]), re = ids.filter(s => +g.r[s] && !+g.s[s]), lv = ids.map(s => se.includes(s) ? 2 : 0), m = missing(lv), steps = [];
  steps.push({ h: '兩條向量讀成三種角色', lv, relay: re, d: `感測：${sn(se)}；中繼：${sn(re)}；睡眠：${sn(ids.filter(s => !se.includes(s) && !re.includes(s)))}。` });
  steps.push({ h: '檢查覆蓋', lv, relay: re, bad: m, d: m.length ? `${tn(m)} 沒蓋到。` : `${T.length} 個目標都有感測節點蓋到。中繼節點不負責感測。` });
  const r = reach([...se, ...re], RC2), cut = se.filter(s => !r.ok.includes(s));
  steps.push({ h: '檢查連不連得到 BS', lv, relay: re, bad: m, links: r.edges.map(e => [...e, 'dash']), hot: cut, d: cut.length ? `${sn(cut)} 和 BS 之間沒有通路。` : '從 BS 往外找，開啟的節點都找得到。虛線只表示「連得到」，論文沒有決定誰傳給誰。' });
  const ok = !m.length && !cut.length;
  steps.push({ h: ok ? '合法，計算成本' : '不合法，直接丟掉', lv, relay: re, bad: m, links: r.edges.map(e => [...e, 'dash']), hot: cut,
    d: ok ? `感測節點付 1＋2、中繼節點付 2：${se.length} × 3 ＋ ${re.length} × 2 ＝ ${se.length * 3 + re.length * 2}。比舊位置低才換過去。` : '不修復也不給懲罰分數，保留原來的位置。' });
  return steps;
}

function decodeXu(g) {
  const on = g.on.map(Number), steps = [], lv = () => on.map(x => x ? 2 : 0), act = () => ids.filter(s => on[s]);
  const fit = () => { const c = covered(lv()).length / T.length, z = 1 - act().length / 4, e = EMAX / E0.reduce((a, b) => a + b); return [.6 * c + .2 * z + .2 * e, c, z, e]; };
  const say = () => { const [v, c, z, e] = fit(); return `0.6 × 覆蓋率 ${f2(c)} ＋ 0.2 × 休眠率 ${f2(z)} ＋ 0.2 × 電量項 ${f2(e)} ＝ ${f2(v)}`; };
  steps.push({ h: '1 就開、0 就睡', lv: lv(), bad: missing(lv()), d: `開 ${sn(act())}。沒有別的解碼步驟。` });
  steps.push({ h: '評分', lv: lv(), bad: missing(lv()), d: say() + '。' });
  const cut = [];
  for (const s of act().sort((a, b) => E0[a] - E0[b])) { const t = lv(); t[s] = 0; if (covered(t).length === covered(lv()).length) { on[s] = 0; cut.push(s); } }
  steps.push({ h: 'GA 的定向突變', lv: lv(), bad: missing(lv()), d: cut.length ? `${sn(cut)} 是多餘的，把 1 改成 0。新分數：${say()}。` : '沒有多餘的 1 可以改成 0。' });
  const a = act(); if (!a.length) return steps;
  const sc = s => E0[s] / 100 + (DMAX - D(s, BS)) / (DMAX - DMIN), ch = a.reduce((x, y) => sc(y) > sc(x) ? y : x);
  steps.push({ h: '另外選群首', lv: lv(), bad: missing(lv()), ch: [ch], d: `電多、離 BS 近的機率高。這裡假設抽到 ${NAME[ch]}。` });
  const links = a.map(s => [s, s === ch || D(s, BS) < D(s, ch) ? BS : ch]);
  steps.push({ h: '依距離決定傳給誰', lv: lv(), bad: missing(lv()), ch: [ch], links, d: links.filter(l => l[0] !== ch).map(([s, p]) => `${NAME[s]} 離群首 ${f1(D(s, ch))}、離 BS ${f1(D(s, BS))}，所以傳給 ${NAME[p]}`).concat(`${NAME[ch]} 傳給 BS`).join('；') + '。染色體裡沒有這些資訊。' });
  return steps;
}

function decodeNaresh(g) {
  const act = ids.filter(s => +g.on[s]), lv = ids.map(s => act.includes(s) ? 2 : 0), m = missing(lv), steps = [];
  steps.push({ h: 'DQN 決定誰醒著', lv, bad: m, d: `醒著：${sn(act)}。` + (m.length ? `${tn(m)} 沒蓋到，但後面的步驟不會再檢查覆蓋。` : '後面只在醒著的節點裡挑。') });
  const ch = act.filter(s => 1 / (1 + Math.exp(-g.z[s])) > .5);
  steps.push({ h: '第一條向量變成群首', lv, bad: m, ch, d: act.map(s => `${NAME[s]} 的 ${g.z[s]} 壓成 ${f2(1 / (1 + Math.exp(-g.z[s])))}`).join('、') + `。超過 0.5 就是群首：${sn(ch)}。` });
  if (!ch.length) { steps.push({ h: '沒有群首', lv, bad: m, d: '沒有群首會被扣分。' }); return steps; }
  const mem = act.filter(s => !ch.includes(s)).map(s => [s, ch.reduce((x, y) => D(s, y) < D(s, x) ? y : x)]);
  steps.push({ h: '其他節點加入群首', lv, bad: m, ch, links: mem, d: mem.length ? mem.map(([s, c]) => `${NAME[s]} 加入 ${NAME[c]}`).join('；') + '。' : '醒著的都是群首，沒有成員要分配。' });
  const src = ch.reduce((x, y) => D(y, BS) > D(x, BS) ? y : x), used = [];
  const walk = () => {
    let n = src; const path = [src], why = [];
    while (n !== BS) {
      if (D(n, BS) <= RC) { path.push(BS); break; }
      const c = ch.filter(x => !path.includes(x) && !used.includes(x) && D(n, x) <= RC);
      if (!c.length) { path.push(BS); why.push('沒有可用的鄰居，直接結束在 BS'); break; }
      why.push(c.map(x => `${NAME[x]}：${f1(D(n, x))} × ${g.x[x]} ＝ ${f1(D(n, x) * g.x[x])}`).join('；'));
      n = c.reduce((x, y) => D(n, y) * g.x[y] < D(n, x) * g.x[x] ? y : x); path.push(n);
    }
    used.push(...path.slice(1, -1)); return { path, why };
  };
  const seg = (p, st) => p.slice(0, -1).map((a, i) => [a, p[i + 1], st]);
  const a = walk(), la = [...mem, ...seg(a.path)];
  steps.push({ h: '第二條向量變成路徑', lv, bad: m, ch, links: la, d: `從最遠的 ${NAME[src]} 開始，每一跳選「成本 × 優先值」最低的鄰居。${a.why.join('。') || '它可以直達 BS'}。路徑：${a.path.map(x => NAME[x]).join(' → ')}。` });
  const b = walk();
  if (b.path.length > 2 && a.path.length > 2) steps.push({ h: '再找一條不重疊的路', lv, bad: m, ch, links: [...la, ...seg(b.path, 'dash')], d: `避開用過的中繼：${b.path.map(x => NAME[x]).join(' → ')}（虛線）。多條路用「重疊越多分數越差」來分開。` });
  return steps;
}

function decodeKaba(g) {
  const E = g.e.map(Number), lv = [0, 0, 0, 0], steps = [];
  while (missing(lv).length) {
    const m = missing(lv), sc = ids.map(s => lv[s] ? 0 : sees(s, 2).filter(t => m.includes(t)).length * E[s]), s = desc(sc)[0];
    if (!sc[s]) break; lv[s] = 2;
    steps.push({ h: `補覆蓋：開 ${NAME[s]}`, lv: [...lv], hot: [s], bad: missing(lv), d: `能補幾個目標 × 剩餘電量 ÷ 成本：${ids.filter(x => sc[x]).map(x => `${NAME[x]} ${sc[x]}`).join('、')}。選最高的。` });
  }
  const act = () => ids.filter(s => lv[s]);
  for (let k = 0; k < 4; k++) {
    const r = reach(act(), RC2), cut = act().filter(s => !r.ok.includes(s));
    steps.push({ h: '從 BS 往外找', lv: [...lv], hot: cut, links: r.edges.map(e => [...e, 'dash']), d: cut.length ? `${sn(cut)} 找不到，要補開 sensor。` : '開啟的 sensor 都找得到。' });
    if (!cut.length) break;
    const sc = ids.map(s => lv[s] ? 0 : cut.filter(c => D(c, s) <= RC2).length * E[s]), s = desc(sc)[0];
    if (!sc[s]) break; lv[s] = 2;
    steps.push({ h: `補連線：開 ${NAME[s]}`, lv: [...lv], hot: [s], d: `能接上幾顆 × 剩餘電量 ÷ 成本：${ids.filter(x => sc[x]).map(x => `${NAME[x]} ${sc[x]}`).join('、')}。選最高的。` });
  }
  const c = { [BS]: 0 }, nx = {}, todo = act();                       // 容量夠時，最省電的流量＝每包走最省電路徑
  for (let k = 0; k < 5; k++) for (const s of todo) for (const p of [BS, ...todo]) if (p !== s && D(s, p) <= RC2 && c[p] !== undefined && !(c[s] <= c[p] + pc(s, p))) { c[s] = c[p] + pc(s, p); nx[s] = p; }
  const links = todo.filter(s => s in nx).map(s => [s, nx[s]]), load = {};
  for (const [s] of links) for (let n = s; n !== BS; n = nx[n]) load[n] = (load[n] || 0) + 1;
  steps.push({ h: '解線性規劃，算出流量', lv: [...lv], links, bad: missing(lv), d: links.map(([s, p]) => `${NAME[s]} → ${NAME[p]} 流 ${load[s]} 包`).join('；') + '。目標是這一期總耗電最少。' });
  return steps;
}
