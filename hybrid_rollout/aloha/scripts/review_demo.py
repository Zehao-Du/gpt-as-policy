"""Build a local, offline page for selecting and annotating exported demo keyframes."""

import argparse
import json
from pathlib import Path


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>示教关键帧粗选与标记</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f4f6;color:#17212b;font:15px system-ui,sans-serif}
header{position:sticky;top:0;z-index:2;background:#fff;border-bottom:1px solid #d7dce2;padding:14px 24px}
h1{font-size:21px;margin:0 0 7px}p{margin:6px 0;line-height:1.55}.muted{color:#596777;font-size:13px}
button,input,textarea{font:inherit}button{padding:8px 14px;border:1px solid #bac4cf;border-radius:6px;background:#fff;cursor:pointer}
button.primary{background:#166448;color:#fff;border-color:#166448}nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-top:9px}
main{max-width:1500px;margin:auto;padding:18px}article{background:white;border:2px solid transparent;border-radius:9px;margin:0 0 20px;padding:15px;box-shadow:0 1px 5px #0001}
article.chosen{border-color:#21825e}.framehead{display:flex;gap:16px;align-items:center;margin-bottom:10px}
input[type=checkbox]{width:19px;height:19px;vertical-align:middle;margin-right:7px}.views{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
figure{margin:0}figure img{width:100%;display:block;cursor:zoom-in;border-radius:5px;background:#e8ebee}figcaption{font-size:13px;color:#596777;margin-bottom:5px}
.fields{display:grid;grid-template-columns:1fr 2fr 2fr;gap:12px;margin-top:12px}label.field{display:flex;flex-direction:column;gap:5px;font-size:13px}
input[type=text],textarea{width:100%;border:1px solid #bac4cf;border-radius:5px;padding:7px}textarea{min-height:70px;resize:vertical}
dialog{border:0;padding:14px;max-width:96vw;max-height:96vh;border-radius:8px}dialog::backdrop{background:#000a}dialog img{display:block;max-height:82vh;max-width:90vw;margin-top:10px}
@media(max-width:800px){.fields{grid-template-columns:1fr}.views{gap:5px}header{padding:10px}main{padding:8px}}
</style></head><body>
<header><h1>示教关键帧粗选与标记</h1>
<p id="source" class="muted"></p>
<p>先勾选 4～8 个关键时刻，再填写阶段、到下一帧的操作，以及该操作在后续画面中的结果。点击图片可放大。</p>
<p class="muted">标注按真实采集时间排列。下载的 JSON 请放回本页面所在目录，使图片、原始深度的相对路径保持有效；不会自动传给 Codex。</p>
<nav><strong id="count"></strong><button id="download" class="primary">下载已选示教 JSON</button>
<button id="import">载入上次标注 JSON</button><input id="file" type="file" accept="application/json" hidden>
<label><input id="only" type="checkbox">只看已选</label><span id="saved" class="muted"></span></nav>
</header><main id="frames"></main>
<datalist id="stages"><option value="初始场景"><option value="闭合前"><option value="闭合后">
<option value="试提成功"><option value="搬运"><option value="插入前对齐"><option value="开始啮合">
<option value="后方推入"><option value="完全坐实"><option value="松夹退出"><option value="失败及修正"></datalist>
<dialog id="zoom"><button id="close">关闭大图</button><img id="large" alt="关键帧大图"></dialog>
<script id="data" type="application/json">__DATA__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('data').textContent);
const draftKey='aloha-demo-review:'+data.review_source_directory;
let draft={};
try{draft=JSON.parse(localStorage.getItem(draftKey)||'{}')}catch(e){draft={}}
if(!draft||typeof draft!=='object'||Array.isArray(draft))draft={};
const cards=new Map();
const $=id=>document.getElementById(id);
$('source').textContent=data.source_episode+' · '+data.keyframes.length+' 个候选时刻 · 三路 RGB；原始深度已随关键帧保留';
function status(){
 const count=data.keyframes.filter(f=>draft[f.frame_index]?.selected).length;
 $('count').textContent='已选 '+count+' / '+data.keyframes.length;
 for(const [index,card] of cards){const selected=!!draft[index]?.selected;
  card.classList.toggle('chosen',selected);card.hidden=$('only').checked&&!selected}
}
function save(){
 try{localStorage.setItem(draftKey,JSON.stringify(draft));$('saved').textContent='草稿已缓存到本浏览器，请下载 JSON 留存'}
 catch(e){$('saved').textContent='浏览器未允许缓存，请及时下载 JSON 留存'}
 status();
}
function render(){
 $('frames').replaceChildren();cards.clear();
 for(const frame of data.keyframes){
  const key=String(frame.frame_index);
  if(!draft[key]||typeof draft[key]!=='object')draft[key]={selected:false,stage:frame.stage||'',
   action_to_next:frame.action_to_next||'',observed_result:frame.observed_result||''};
  const annotation=draft[key];const card=document.createElement('article');cards.set(frame.frame_index,card);
  const head=document.createElement('div');head.className='framehead';
  const label=document.createElement('label');const checkbox=document.createElement('input');checkbox.type='checkbox';checkbox.checked=!!annotation.selected;
  checkbox.addEventListener('change',()=>{annotation.selected=checkbox.checked;save()});
  label.append(checkbox,document.createTextNode('保留这一时刻'));
  const info=document.createElement('strong');info.textContent='t='+frame.t_s.toFixed(3)+' 秒 · 帧号 '+frame.frame_index;
  head.append(label,info);card.append(head);
  const views=document.createElement('div');views.className='views';
  for(const [name,text] of [['front','前相机'],['left','左腕'],['right','右腕']]){
   if(!frame.images[name])continue;
   const figure=document.createElement('figure'),caption=document.createElement('figcaption'),img=document.createElement('img');
   caption.textContent=text;img.src=frame.images[name];img.alt=text+' t='+frame.t_s.toFixed(3);img.loading='lazy';
   img.addEventListener('click',()=>{$('large').src=img.src;$('large').alt=img.alt;$('zoom').showModal()});
   figure.append(caption,img);views.append(figure);
  }
  card.append(views);const fields=document.createElement('div');fields.className='fields';
  for(const [name,text,placeholder] of [
   ['stage','阶段标签','例如：闭合前、试提成功、插入前对齐'],
   ['action_to_next','从本帧到下一张已选帧的操作','例如：保持手臂姿态闭合夹爪，随后短距离试提'],
   ['observed_result','该操作在后续画面中的结果','例如：插头整体离开木托，随夹爪移动']]){
   const field=document.createElement('label');field.className='field';field.append(document.createTextNode(text));
   const input=document.createElement(name==='stage'?'input':'textarea');
   if(name==='stage'){input.type='text';input.setAttribute('list','stages')}
   input.placeholder=placeholder;input.value=annotation[name]||'';
   input.addEventListener('input',()=>{annotation[name]=input.value;save()});field.append(input);fields.append(field);
  }
  card.append(fields);$('frames').append(card);
 }
 status();
}
$('only').addEventListener('change',status);
$('close').addEventListener('click',()=>$('zoom').close());
$('download').addEventListener('click',()=>{
 const selected=data.keyframes.filter(frame=>draft[frame.frame_index]?.selected).map(frame=>{
  const annotation=draft[frame.frame_index];return {...frame,stage:annotation.stage.trim(),
   action_to_next:annotation.action_to_next.trim(),observed_result:annotation.observed_result.trim()};
 });
 if(!selected.length){alert('请先勾选至少一个关键时刻。');return}
 const result={...data,keyframes:selected,annotated_at:new Date().toISOString()};
 const blob=new Blob([JSON.stringify(result,null,2)],{type:'application/json;charset=utf-8'});
 const url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='demonstration_selected.json';
 document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
$('import').addEventListener('click',()=>$('file').click());
$('file').addEventListener('change',async event=>{
 try{
  const file=event.target.files[0];if(!file)return;const imported=JSON.parse(await file.text());
  if(imported.source_episode!==data.source_episode||!Array.isArray(imported.keyframes))throw Error('示教来源不一致');
  if(imported.keyframes.some(frame=>!cards.has(frame.frame_index)))throw Error('部分帧不在当前粗选中，请使用原粗选页面');
  const incoming=new Map(imported.keyframes.map(frame=>[frame.frame_index,frame]));
  for(const frame of data.keyframes){const item=incoming.get(frame.frame_index);
   draft[frame.frame_index]={selected:!!item,stage:typeof item?.stage==='string'?item.stage:'',
    action_to_next:typeof item?.action_to_next==='string'?item.action_to_next:'',
    observed_result:typeof item?.observed_result==='string'?item.observed_result:''};
  }
  render();save();
 }catch(e){alert('无法载入：'+e.message)}
 event.target.value='';
});
render();
</script></body></html>
'''


def build_review(directory):
    directory = directory.resolve()
    data = json.loads((directory / "demonstration.json").read_text(encoding="utf-8"))
    if data.get("format") != "aloha_demo_keyframes_v1" or not data.get("keyframes"):
        raise ValueError("Expected exported demonstration keyframes")
    for frame in data["keyframes"]:
        for relative in frame["images"].values():
            target = (directory / relative).resolve()
            if not target.is_relative_to(directory) or not target.is_file():
                raise ValueError(f"Missing image or image path outside keyframe directory: {relative}")
    data["review_source_directory"] = str(directory)
    serialized = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    output = directory / "review.html"
    output.write_text(PAGE.replace("__DATA__", serialized), encoding="utf-8")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing exported demonstration.json")
    args = parser.parse_args(argv)
    print(f"用浏览器打开：{build_review(args.directory)}")
    print("勾选、填写说明后下载 demonstration_selected.json，并放回该粗选目录。")


if __name__ == "__main__":
    main()
