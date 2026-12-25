"""Create figures from the public CSVs and MJCF files using a CJK system font."""
from xml.etree import ElementTree as ET
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
import numpy as np
from summarize import TASKS, ROOT, DATA, read, column

out = ROOT / "docs/figures"
out.mkdir(exist_ok=True, parents=True)
fonts = {f.name for f in fm.fontManager.ttflist}
choices = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Source Han Sans SC", "PingFang SC", "Heiti TC", "Heiti SC", "Arial Unicode MS", "Microsoft YaHei"]
font = next((x for x in choices if x in fonts), None)
if not font:
    raise SystemExit("Install a CJK font such as Noto Sans CJK SC and refresh Matplotlib's cache.")
ink, grey = "#142B41", "#435D71"
colors = ["#007C80", "#CB572A"]
plt.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 11,
                     "axes.titleweight": "bold", "text.color": ink, "axes.labelcolor": grey,
                     "xtick.color": grey, "ytick.color": grey, "axes.edgecolor": "#CAD5DF",
                     "axes.spines.top": False, "axes.spines.right": False})
labels = ["原空间", "窄空间"]
tasks = [t[5] + " m/s  " + labels[i%2] for i,t in enumerate(TASKS)]


def save(fig, name, title, note):
    fig.text(.045, .955, title, fontsize=18, weight="bold", va="top")
    fig.text(.045, .035, note, fontsize=10, color=grey, va="bottom")
    fig.savefig(out / (name + ".png"), dpi=155, facecolor="white")
    plt.close(fig)


def learning():
    raw = read("training.csv")
    fig, panels = plt.subplots(3,3,figsize=(13.4,9.2))
    fig.subplots_adjust(left=.09, right=.97, top=.84, bottom=.13, wspace=.24, hspace=.27)
    for j, target in enumerate((2,5,8)):
        for i, (name, lab) in enumerate([("eval/velocity","平均速度 (m/s)"),("eval_return","平均回报"),("eval/body_nodes","身体节点数")]):
            ax = panels[i,j]
            ax.grid(axis="y", color="#E2E8EF")
            ax.set_xlim(0,61)
            ax.set_xticks([0,15,30,45,60])
            if i == 0:
                ax.axhline(target, ls="--", color=ink, lw=1)
                ax.set_title(f"目标 {target} m/s", pad=8)
            if i == 2:
                ax.set_ylim(0,31)
                ax.set_xlabel("训练环境步（百万）")
            if j == 0:
                ax.set_ylabel(lab)
            for k,t in enumerate(TASKS[j*2:j*2+2]):
                values = [r for r in raw if r["task"]==t]
                x = column(values, "train_steps") / 1e6
                y = column(values, name)
                ax.plot(x,y,c=colors[k],alpha=.18,lw=.8)
                ax.plot(x[19:],np.convolve(y, np.ones(20)/20, "valid"),c=colors[k],label=labels[k],lw=1.8)
    fig.legend(*panels[0,0].get_legend_handles_labels(), ncol=2, frameon=False, loc="upper right", bbox_to_anchor=(.98,.97))
    save(fig,"learning","速度、回报和身体如何随训练变化","浅线为每轮训练内评估，深线为最近 20 轮均值。虚线为目标速度。每组独立训练一次，按环境步对齐。")


def anatomy():
    fig = plt.figure(figsize=(14.5,7.6))
    grid = fig.add_gridspec(2,4,left=.023,right=.98,top=.81,bottom=.13,wspace=.03,hspace=.38)
    geom = {r["task"]:r for r in read("../results/body.csv")}
    for j,task in enumerate(["initial"]+TASKS):
        idx = j-1
        a=fig.add_subplot(grid[:,0] if not j else grid[idx%2,1+idx//2])
        if not j:
            pos=grid[0,0].get_position(fig)
            a.set_position([pos.x0, .47-pos.height/2, pos.width, pos.height])
        root=ET.parse(DATA/"bodies"/(task+".xml")).find("./worldbody/body")
        palette=["#008881","#D57635","#4C72AE","#9F6094"]
        for color,b in zip(palette,root.findall("body")):
            for g in b.iter("geom"):
                p,q = np.fromstring(g.get("fromto"),sep=" ").reshape(2,3)[:,:2]
                dx=q-p
                side=np.array([-dx[1],dx[0]])/np.linalg.norm(dx)*float(g.get("size"))
                a.fill(*np.array([p+side,p-side,q-side,q+side]).T,facecolor=color,alpha=.47)
                a.plot(*np.array([p,q]).T,c=color,lw=1.6)
            for hinge in b.iter("joint"):
                xy=np.fromstring(hinge.get("pos"),sep=" ")[:2]
                a.add_patch(Circle(xy,.047,color=ink,zorder=4))
        a.add_patch(Circle([0,0],.25,color=ink,zorder=5))
        a.set(aspect="equal",xlim=(-2.08,2.08),ylim=(-2.08,2.08))
        a.axis("off")
        d=geom[task]
        label=tasks[idx] if j else "初始身体"
        a.set_title(f"{label}   ·   {d['nodes']} 节点",fontsize=12,color=colors[idx%2] if j else ink,pad=2)
        a.text(.5,-.04,"四支节点数   "+d["branches"],ha="center",transform=a.transAxes,fontsize=10,color=grey)
        if not j:
            a.plot([-0.5,0.5],[-1.25,-1.25],lw=2,color=ink)
            a.text(0,-1.62,"1 m",ha="center")
    save(fig,"anatomy","保留四条主枝，向外增加连杆与铰链","同一比例的俯视示意图取自实际 XML，颜色对应四条主枝，黑点表示关节。高度重合处请对照支节点数。中心球单独计为一个节点。")


def load_grid():
    summary={(r["task"],r["condition"]):r for r in read("../results/summary.csv")}
    fig, axs=plt.subplots(1,2,figsize=(13.6,5.8))
    fig.subplots_adjust(left=.13,right=.98,top=.74,bottom=.19,wspace=.28)
    for k,ax in enumerate(axs):
        tab=np.array([[float(summary[(t,x)][("rel_mae","full")[k]]) for x in ("0","25","50","100","1kg")] for t in TASKS])
        score=tab/20 if k else 1-np.clip(tab/.6,0,1)
        palette=LinearSegmentedColormap.from_list("score",["#B13E2F","#F4AF71","#FAF6ED","#A6DBD2","#087672"])
        ax.imshow(score,cmap=palette,vmin=0,vmax=1,aspect="auto")
        ax.set_title(["相对速度误差  ·  越低越好","跑满 40 秒的回合数  ·  共 20 次"][k],pad=11,fontsize=13)
        ax.set_xticks(range(5),["空载","+25%","+50%","+100%","+1 kg"])
        ax.set_yticks(range(6),tasks if k==0 else [labels[i%2] for i in range(6)])
        ax.tick_params(length=0,pad=7)
        for s in ax.spines.values(): s.set_visible(False)
        for i in range(6):
            for j in range(5):
                ax.text(j,i,(f"{tab[i,j]:.0f}" if k else f"{tab[i,j]:.1%}"),ha="center",va="center",
                        color="white" if score[i,j]>.83 or score[i,j]<.12 else ink,fontsize=12)
        ax.axvline(3.5,color="white",lw=4)
        for y in (1.5,3.5): ax.axhline(y,color="white",lw=3)
    save(fig,"payload","负载增加后，跟速误差和提前终止要一起看","前四列按各自空载质量加重，末列统一加 1 kg。左图只计算实际执行步的误差，右图保留提前终止的影响。")


def failure():
    fig, axes=plt.subplots(2,1,figsize=(12,6.2),sharex=True)
    fig.subplots_adjust(left=.1,right=.96,top=.83,bottom=.18,hspace=.22)
    for i,pct in enumerate([0,100]):
        a=read(f"traces/speed8_narrow_{pct}_20000.trace.csv")
        time=column(a,"step")*.04
        for j,(field, label, line) in enumerate([("vx","前进速度 (m/s)",8),("tilt_deg","躯干倾角 (°)",60)]):
            ax=axes[j]
            ax.grid(axis="y",color="#DCE4EB")
            ax.set_xlim(0,10)
            ax.plot(time,column(a,field),color=colors[i],label=("空载","+100% 自重")[i],lw=1.35)
            ax.set_ylabel(label)
            if i:
                ax.axhline(line,ls="--",lw=1,color=ink)
                ax.axvline(7.12,ls=":",color=grey)
                ax.scatter([7.12],[float(a[-1][field])],color=colors[1],s=35,zorder=4)
    axes[1].text(7.31,48,"7.12 s 触发终止",color=colors[1],fontsize=11)
    axes[1].set_xlabel("时间 (s)")
    axes[0].legend(ncol=2,loc="upper right",bbox_to_anchor=(1.02,1.45),frameon=False)
    save(fig,"failure","8 m/s 窄空间   |   同一次初始化下的动作失稳","只展示前 10 秒。虚线分别表示 8 m/s 目标速度和 60° 倾角上限。橙线止于第 178 个控制步，之后无观测值。")


if __name__ == "__main__":
    learning()
    anatomy()
    load_grid()
    failure()
