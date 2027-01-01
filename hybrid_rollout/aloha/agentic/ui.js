document.getElementById('hint').textContent =
  '每 2 秒刷新。按模型回复轮次查看代码、工具调用和反馈。相机快照标明采集时机，结束报告来自模型自评。';
const controls = el('div', 'controls');
const selector = el('select');
selector.setAttribute('aria-label', '任务记录');
const follow = el('input');
follow.type = 'checkbox';
follow.checked = true;
const label = el('label');
label.append(follow, '跟随最新轮次');
controls.append('任务记录', selector, label);
root.before(controls);
root.className = 'agent';
let episode, turn, revision, loading = false;
const api = '/api/agentic';
const seconds = n => n == null ? '—' : Number(n).toFixed(2) + ' s';
const flags = {true:'允许执行', false:'只读预览'};

function heading(parent, text, note='') {
  const row = el('div','output-header');
  row.append(el('strong','',text), el('span','',note));
  parent.append(row);
}
function gallery(parent, files) {
  const grid = el('div','cameras');
  for (const file of files) {
    const demo = file.startsWith('data:');
    const title = demo ? '示例画面' : file.split('/').pop().replace(/\.jpg$/, '');
    const tile = el('div','camera-cell');
    const image = el('img');
    image.alt = title;
    image.loading = 'lazy';
    image.src = demo ? file : api + '/' + episode.id + '/' + file;
    const link = el('a');
    link.href = image.src;
    link.target = '_blank';
    link.rel = 'noopener';
    link.append(image);
    tile.append(el('span','',title),link);
    grid.append(tile);
  }
  parent.append(grid);
}
function archive(body, files, title) {
  if (!files.length) return;
  const box=el('details');
  box.append(el('summary','', title + ' · ' + files.length));
  box.ontoggle=()=>{ if (box.open && box.children.length===1) gallery(box,files); };
  body.append(box);
}
function renderCell(body, cell) {
  heading(body, 'Python · Cell ' + cell.cell,
          'Step ' + cell.step_before + ' → ' + cell.step_after + ' · ' + seconds(cell.seconds));
  body.append(el('pre','',cell.code));
  if (cell.error) body.append(el('div','alert',cell.error));
  if (cell.stopped || cell.restarted)
    body.append(el('div','alert', cell.stopped ? '执行已停止' : 'Python 环境已重启'));
  if (cell.calls?.length) {
    const wrap = el('div','calls'), table = el('table'), head = table.createTHead().insertRow();
    for (const title of ['工具','参数','耗时']) head.append(el('th','',title));
    const rows = table.createTBody();
    for (const call of cell.calls) {
      const row = rows.insertRow();
      for (const text of [call.name, call.args, seconds(call.s)]) row.append(el('td','',text));
    }
    wrap.append(table);
    body.append(wrap);
  }
  if (cell.output) detail(body, 'Python 输出',cell.output);
  const feedback = episode.states.filter(s => s.step > cell.step_before && s.step <= cell.step_after);
  if (feedback.length) detail(body, '本次状态记录 · ' + feedback.length, feedback);
}
function render() {
  const d = episode;
  const turns = [...new Set([...d.replies, ...d.cells].map(r=>r.turn))].sort((a,b)=>a-b);
  if (follow.checked || !turns.includes(turn)) turn = turns.at(-1);
  const reply = d.replies.find(r=>r.turn === turn);
  const cells = d.cells.filter(c=>c.turn === turn);
  const card = el('section','card'), body = el('div','card-body raw');
  card.append(body);
  const top = el('div','call-head');
  const error = d.end && d.end.includes('error');
  top.append(el('h2','call-title',d.task || d.id), el('span','mode',flags[d.execute] || '执行模式未知'),
             el('span','badge ' + (error?'error':d.end?'completed':'pending'),d.end || '尚无结束记录'));
  body.append(top, el('p','',d.instruction || '等待任务卡…'));
  const metrics = el('div','telemetry');
  metric(metrics,'模型',d.model || '—');
  metric(metrics,'推理强度',d.effort || '—');
  metric(metrics,'回复',d.replies.length);
  metric(metrics,'代码单元',d.cells.length);
  metric(metrics,'最新 Step',d.states.at(-1)?.step ?? 0);
  if (d.seconds != null) metric(metrics,'总耗时',seconds(d.seconds));
  if (d.tokens) metric(metrics,'总输入 / 输出 tokens',d.tokens.prompt + ' / ' + d.tokens.completion);
  body.append(metrics);
  total.textContent = d.id;
  if (d.finish) body.append(el('p','', '模型报告 · ' + d.finish.status + ' · ' + (d.finish.summary || '')));
  if (d.errors?.length) body.append(el('div','alert',pretty(d.errors)));
  const track = el('div','track turns');
  heading(body, turn ? '第 ' + turn + ' 轮' : '等待首轮回复', '红色下划线表示代码单元报错');
  for (const n of turns) {
    const button = el('button',n===turn?'active':'',n);
    if (d.cells.some(c=>c.turn===n && c.error)) button.classList.add('failed');
    button.onclick = () => { follow.checked=false; turn=n; render(); };
    track.append(button);
  }
  body.append(track);
  const prior = d.cells.filter(c=>c.turn<=turn);
  const frames = d.images.filter(f=>f.startsWith('frames/'));
  const groups = prior.map(c=>'frames/cell'+String(c.cell).padStart(3,'0')+'_')
                      .filter(prefix=>frames.some(f=>f.startsWith(prefix)));
  const group = groups.at(-1);
  const photos = d.images.filter(f=>!f.startsWith('frames/'));
  const views = group ? frames.filter(f=>f.startsWith(group)) :
      photos.filter(f=>f.includes('_start_') || f.startsWith('data:'));
  if (views.length) {
    heading(body, group ? '动作后快照 · Cell ' + Number(group.match(/\d+/)[0]) : '任务开始时的相机画面',
            '截至所选轮次最近的快照 · 点击查看原图');
    gallery(body,views);
  }
  const step = prior.at(-1)?.step_after ?? 0;
  const state = follow.checked ? d.states.at(-1) : d.states.filter(s=>s.step<=step).at(-1);
  if (state?.arms) {
    for (const [side, name] of [['left','左臂'], ['right','右臂']]) {
      const arm = state.arms[side];
      if (!arm) continue;
      const row=el('div','telemetry');
      metric(row,'反馈 Step',state.step);
      metric(row,name+' TCP XYZ · mm',arm.xyz.map(x=>(x*1000).toFixed(1)).join(' / '));
      metric(row,'夹爪 · mm',Number(arm.gripper_mm).toFixed(1));
      body.append(row);
    }
    detail(body,'机械臂反馈',state);
  }
  if (reply) {
    heading(body,'模型回复 · ' + (reply.calls || []).join(' / '),seconds(reply.seconds) +
            (reply.usage ? ' · 输入 / 输出 tokens ' + reply.usage.prompt + ' / ' + reply.usage.completion : ''));
    if (reply.text) body.append(el('p','',reply.text));
  }
  for (const cell of cells) renderCell(body,cell);
  if (!cells.length && reply?.calls?.includes('python')) body.append(el('p','muted','等待代码执行记录…'));
  if (d.turn_images?.[turn]?.length) {
    heading(body,'本轮工具返回的图片','供后续模型推理使用');
    gallery(body,d.turn_images[turn]);
  }
  archive(body,photos,'整次任务的图片记录');
  archive(body,frames,'整次任务的动作后快照');
  if (d.prompt) detail(body,'提示词与任务卡',d.prompt);
  detail(body,'全部状态记录',d.states);
  root.replaceChildren(card);
  const active = track.querySelector('.active');
  if (active) track.scrollLeft = active.offsetLeft - track.offsetLeft - track.clientWidth/2;
}
async function getJSON(path) {
  const res = await fetch(path,{cache:'no-store'});
  if (!res.ok) throw Error('HTTP ' + res.status);
  return res.json();
}
async function refresh() {
  if (loading) return;
  loading=true;
  try {
    const runs=await getJSON(api);
    const selected=selector.value;
    const pinned=runs.some(r=>r.id===selected) ? selected : '';
    if (selector.dataset.ids !== JSON.stringify(runs.map(r=>r.id))) {
      selector.replaceChildren(new Option('自动选择最新任务',''), ...runs.map(r=>new Option(r.id,r.id)));
      selector.value=pinned;
      selector.dataset.ids=JSON.stringify(runs.map(r=>r.id));
    }
    const run=runs.find(r=>r.id===pinned) || runs[0];
    if (!run) {
      root.textContent='暂无 Agentic 记录。启动 Agentic 后会自动显示。';
      total.textContent='';
      episode=revision=null;
      return;
    }
    if (episode?.id===run.id && revision===run.revision) return;
    const next=await getJSON(api+'/'+run.id);
    if (selector.value!==pinned) return;
    if (episode?.id!==next.id) follow.checked=true;
    episode=next;
    render();
    revision=run.revision;
  } catch(error) {
    revision=null;
    root.textContent='读取失败，稍后重试 · '+error.message;
  } finally { loading=false; }
}
selector.onchange=refresh;
follow.onchange=()=>{if (episode) render();};
refresh();
setInterval(refresh,2000);
