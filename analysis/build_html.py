"""Create the offline HTML edition. No requests or external scripts."""
import json
import markdown
from summarize import ROOT, read

docs = ROOT / "docs"
html = markdown.markdown((docs / "REPORT.md").read_text(), extensions=["tables", "fenced_code"])
html = html.replace('<table>', '<div class="wide"><table>').replace('</table>', '</table></div>')
html = html.replace('href="index.html"', 'href="#watch"')
for n in range(1, 8):
    html = html.replace(f'<h2>{n}　', f'<h2 id="part{n}">{n}　')
videos = {r["video"]: [round(float(r["video_mean_speed"]), 3), float(r["seconds"])]
          for r in read("videos.csv")}
assert len(videos) == 19
for v in videos:
    assert (docs / "video" / v).is_file()
player = """
<section id="watch" aria-label="动作视频对照">
<h3>同步观察同一个控制器</h3>
<div class="bar">
<label>目标速度 <select id="speed"><option>2</option><option>5</option><option selected>8</option></select> m/s</label>
<label>尺寸范围 <select id="space"><option value="original">原空间</option><option value="narrow" selected>窄空间</option></select></label>
<label>加重 <select id="load"><option value="50">50%</option><option value="100" selected>100%</option></select></label>
</div>
<div class="tiles">
<figure><b>初始身体</b><video muted playsinline preload="metadata" controls></video><figcaption></figcaption></figure>
<figure><b>最终身体 · 空载</b><video muted playsinline preload="metadata" controls></video><figcaption></figcaption></figure>
<figure><b id="loaded">最终身体 · 加重</b><video muted playsinline preload="metadata" controls></video><figcaption></figcaption></figure>
</div>
<div class="bar"><button id="play">从头同步播放</button><button id="stop">全部暂停</button>
<label>倍速 <select id="rate"><option>0.25</option><option>0.5</option><option selected>1</option><option>2</option></select></label>
<span id="feedback" aria-live="polite"></span></div>
<small>仅 8 m/s 窄空间提供 100% 加重的失败录像。短片在回合终止时停下。视频需与报告位于同一份解压目录中。</small>
</section>
<script>
const movieData = __DATA__;
const get = id => document.getElementById(id);
const clips = Array.from(document.querySelectorAll('#watch video'));
function pauseAll(){ clips.forEach(v=>v.pause()); }
function update(){
  pauseAll();
  const t='speed'+get('speed').value+'_'+get('space').value;
  const allowHeavy=t==='speed8_narrow';
  get('load').options[1].disabled=!allowHeavy;
  if(!allowHeavy) get('load').value='50';
  const weight=get('load').value;
  get('loaded').textContent='最终身体 · 加重 '+weight+'%';
  ['initial_0','0',weight].forEach((part,i)=>{
    const key=t+'_'+part+'_20000.mp4';
    const [mean,sec]=movieData[key];
    clips[i].src='video/'+key;
    clips[i].nextElementSibling.textContent=mean.toFixed(2)+' m/s  ·  '+sec+' 秒';
  });
  get('feedback').textContent='';
}
for(const id of ['load','speed','space'])get(id).onchange=update;
get('rate').onchange=()=>clips.forEach(v=>v.playbackRate=Number(get('rate').value));
get('stop').onclick=pauseAll;
get('play').onclick=async()=>{
  try{
    get('feedback').textContent='';
    pauseAll();
    for(const v of clips){v.currentTime=0;v.playbackRate=Number(get('rate').value);}
    await Promise.all(clips.map(v=>v.play()));
  }catch(e){get('feedback').textContent='请检查视频目录，或在下表单独打开 MP4。';}
};
update();
</script>
""".replace("__DATA__", json.dumps(videos))
html = html.replace('<h2 id="part6">6　运动视频、动作解释与失败案例</h2>',
                    '<h2 id="part6">6　运动视频、动作解释与失败案例</h2>' + player)
assert 'id="watch"' in html
page = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>速度、身体与负载 | BodyGen 实验二</title>
<style>
*{box-sizing:border-box}body{background:#eef3f6;color:#193247;margin:0;font:16px/1.82 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}
nav{background:#102b3d;color:#fff;display:flex;gap:1.45em;align-items:center;padding:12px max(4vw,calc((100vw - 1080px)/2));white-space:nowrap;overflow:auto}
nav a{color:#bfe8e6;text-decoration:none;font-size:14px}nav b{letter-spacing:.08em}
main{max-width:1150px;margin:auto;padding:28px clamp(16px,5vw,68px) 72px;background:white}
h1,h2,h3{line-height:1.42;text-wrap:balance}h1{font-size:clamp(27px,4vw,40px);margin:24px 0 6px}
h2{margin:48px 0 20px;padding-top:22px;border-top:2px solid #0c797b;font-size:25px}h3{margin:32px 0 12px}
a{color:#00666e;text-underline-offset:.21em}strong{color:#123b51}p{margin:14px 0}li{padding:3px 0}
.wide{overflow-x:auto;margin:18px 0}table{border-collapse:collapse;font-size:14px;line-height:1.65;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:9px 12px;border-bottom:1px solid #dce5e9;min-width:76px}th{background:#e4f3f2;color:#134c50}tr:nth-child(even){background:#f6f9fa}
img{display:block;width:100%;height:auto;margin:28px auto}code{background:#f0f5f6;overflow-wrap:anywhere}
#watch{border-radius:14px;padding:22px;background:#112f43;color:white;margin-bottom:24px}#watch h3{margin:0 0 14px}
.tiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0}video{display:block;width:100%;aspect-ratio:4/3;margin:7px 0;background:#091b28;border-radius:6px}
.bar{display:flex;flex-wrap:wrap;gap:10px 20px;align-items:center;margin:15px 0}
button,select{padding:7px 12px;border-radius:6px;border:0;font:inherit;font-size:14px;cursor:pointer}button{background:#b5efde;color:#102f41;font-weight:600}#stop{background:#eee}
small,figcaption{color:#c6dce7;font-size:14px}
@media(max-width:760px){.tiles{grid-template-columns:1fr}main{font-size:15px}#watch{padding:15px}table{min-width:640px}}
@media print{body,main{background:white;font-size:10pt}nav,#watch{display:none}h2,h3{break-after:avoid}tr,img{break-inside:avoid}.wide{overflow:visible}th,td{font-size:8pt;min-width:0;padding:4px}img{max-height:65vh;object-fit:contain}}
</style></head><body>
<nav><b>BODYGEN / 02</b><a href="#part1">方法</a><a href="#part2">搜索空间</a><a href="#part3">评估</a><a href="#part4">身体</a><a href="#part5">负载</a><a href="#watch">同步视频</a><a href="#part7">结论</a></nav>
<main>""" + html + "</main></body></html>\n"
(docs / "index.html").write_text(page, encoding="utf-8")
