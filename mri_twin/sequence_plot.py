"""Scientific diagrams of compiled native sequence events; not scanner raster data."""
from dataclasses import replace
import numpy as np
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Rectangle
from .protocol import timing,gre_timing
from .mp2rage import mp_timing

BG="#111923";FG="#d7e4f0";GRID="#435465";RF="#c5a6fa";GRAD="#55d5e9";ADC="#72dba9";MARK="#eacb87"

def sequence_view(p,h,mode="Active events",line=0):
    """Select a genuinely compiled representative line, never fake waveforms."""
    nx,ny,nz=p.matrix
    ky,kz=((ny-1-ny//2,nz-1-nz//2),(0,0),(-ny//2,-nz//2))[line]
    # Avoid Python floor division of negative odd sizes.
    if line==2:ky,kz=-(ny//2),-(nz//2)
    if p.is_2d:kz=0
    if p.family=="EPI":ky=kz=0
    if p.family=="MP2RAGE":
        cycle=mp_timing(p,h)
        q=replace(p,family="GRE",readout="Monopolar",flip_deg=p.mp_flip2_deg if mode=="INV2 kernel" else p.flip_deg)
        t=gre_timing(q,h,ky,kz)
        return dict(t=t,p=q,mode=mode,cycle=cycle,ky=ky,kz=kz,mp=True)
    t=timing(p,h,ky,kz)
    return dict(t=t,p=p,mode=mode if mode in ("Full TR","Active events") else "Active events",cycle=None,ky=ky,kz=kz,mp=False)

def _style(a,label,unit):
    a.set_facecolor(BG);a.set_ylabel(label+"\n"+unit,fontsize=9,color=FG,rotation=0,labelpad=27,va="center")
    a.tick_params(axis="both",colors=FG,labelsize=8,length=3)
    a.yaxis.set_major_locator(MaxNLocator(nbins=3))
    a.grid(axis="x",color=GRID,alpha=.35,lw=.6)
    for k in ("top","right"):a.spines[k].set_visible(False)
    for k in ("left","bottom"):a.spines[k].set_color(GRID)
    a.axhline(0,color=GRID,lw=.8,zorder=1)

def _waveform(events,stop):
    # Explicit baseline between events; sum overlapping trapezoids for invalid
    # protocols, with the compiler's error displayed separately.
    times=np.unique(np.r_[0.,stop,[x for e in events for x in e[:4]]])
    values=np.zeros(len(times))
    for start,rise,fall,end,peak in events:
        if rise>start and end>fall:
            values+=peak*np.maximum(0,np.minimum(np.minimum((times-start)/(rise-start),1),(end-times)/(end-fall)))
    return times*1000,values*1000

def _cycle(fig,p,view):
    t=view["cycle"];a=fig.subplots()
    _style(a,"RF / ADC","train");a.set_ylim(-.12,1.42);a.set_yticks([])
    period=t["mp_cycle_s"]*1000
    a.add_patch(Rectangle((-p.mp_inversion_ms/2,0),p.mp_inversion_ms,.95,color=RF))
    a.annotate("Inversion (efficiency model)",(0,.95),xytext=(8,8),textcoords="offset points",color=RF,fontsize=9)
    rows=[("Inversion",-p.mp_inversion_ms/2,p.mp_inversion_ms/2,f"{p.mp_inversion_efficiency:g}","Ideal inversion efficiency")]
    for i,(start,ti,flip) in enumerate(zip(t["mp_starts_s"],(p.mp_ti1_ms,p.mp_ti2_ms),(p.flip_deg,p.mp_flip2_deg))):
        x=start*1000;duration=t["mp_train_s"]*1000
        a.add_patch(Rectangle((x,0),duration,.72,facecolor=GRAD,edgecolor=GRAD,alpha=.30))
        a.vlines(ti,0,1.03,color=MARK,ls="--",lw=1)
        a.text(x+duration/2,.36,f"INV{i+1}\n{p.matrix[2]} × GRE",ha="center",va="center",color=FG,fontsize=9)
        a.annotate(f"TI{i+1} {ti:g} ms",(ti,1.03),xytext=(0,5),textcoords="offset points",ha="center",color=MARK,fontsize=9)
        rows.append((f"INV{i+1} train",x,x+duration,f"{p.matrix[2]} kernels",f"FA {flip:g}°; centre ADC at {ti:g} ms"))
    a.set_xlim(-max(25,period*.015),period*1.015);a.set_xlabel("Time from inversion centre (ms)",color=FG)
    a.set_title(f"MP2RAGE inversion cycle  |  TR {p.mp_cycle_ms:g} ms  |  kernel TR {p.tr_ms:g} ms",loc="left",color=FG,fontsize=11)
    if t["errors"]:a.text(.99,.98,"Invalid timing: "+"; ".join(t["errors"]),transform=a.transAxes,ha="right",va="top",color="#ffaaaa",fontsize=8,wrap=True)
    return rows

def draw_sequence(fig,p,view):
    fig.clear();fig.set_facecolor(BG)
    if view["mp"] and view["mode"]=="MP2RAGE cycle":return _cycle(fig,p,view)
    q=view["p"];t=view["t"];rows=[]
    axs=fig.subplots(5,1,sharex=True,gridspec_kw={"height_ratios":[1.25,1,1,1,.65],"hspace":.06})
    for a,l,u in zip(axs,("RF","Gx","Gy","Gz","ADC"),("µT","mT/m","mT/m","gate")):_style(a,l,u)
    pulses=t.get("rf_events",[dict(start=t["rf_start_s"],duration=t["rf_s"],rf=t["rf"],role="Excitation",phase=0.,protocol=q)])
    stop=max([t["min_tr_ms"]*.001,*[x[1] for x in t["adc"]],*[e[3] for a in t["waves"].values() for e in a],*[r["start"]+r["duration"] for r in pulses]])
    full=max(stop,q.tr_ms*.001)
    rf_x=[0.];rf_y=[0.]
    for r in sorted(pulses,key=lambda r:r["start"]):
        start=r["start"]*1000;end=(r["start"]+r["duration"])*1000
        x=np.linspace(start,end,len(r["rf"]["envelope"]));y=np.asarray(r["rf"]["envelope"])*r["rf"]["b1_ut"]
        rf_x.extend([start,*x,end]);rf_y.extend([0,*y,0])
        fa=r.get("protocol",q).flip_deg
        axs[0].annotate(f"{fa:g}°",(x[len(x)//2],float(np.max(y))),xytext=(0,3),textcoords="offset points",ha="center",color=RF,fontsize=8)
        rows.append((r["role"],start,end,f"{r['rf']['b1_ut']:.3g} µT",f"{fa:g}°; phase {np.rad2deg(r['phase']):g}°"))
    rf_x.append(full*1000);rf_y.append(0.)
    axs[0].plot(rf_x,rf_y,color=RF,lw=1.35);axs[0].fill_between(rf_x,0,rf_y,color=RF,alpha=.12)
    axs[0].margins(y=.25)
    for a,key in zip(axs[1:4],("Gx","Gy","Gz")):
        x,y=_waveform(t["waves"][key],full)
        a.plot(x,y,color=GRAD,lw=1.25);a.fill_between(x,0,y,color=GRAD,alpha=.13)
        peak=max(float(np.max(np.abs(y))),1.)
        a.set_ylim(-1.15*peak,1.15*peak)
        for start,rise,fall,end,amp in t["waves"][key]:
            rows.append((key,start*1000,end*1000,f"{amp*1000:.3g} mT/m","Compiled trapezoid"))
    ax=axs[4];ax.set_ylim(-.1,1.35);ax.set_yticks([0,1])
    for j,(start,end) in enumerate(t["adc"]):
        x=start*1000;dur=(end-start)*1000
        ax.add_patch(Rectangle((x,0),dur,1,facecolor=ADC,edgecolor=ADC,alpha=.60))
        detail=f"readout {j+1}"
        if "adc_labels" in t:
            y,z,sign=t["adc_labels"][j];detail=f"ky index {y}, kz index {z}, polarity {sign:+d}"
        if len(t["adc"])<=12:
            ax.text(x+dur/2,.5,str(j+1),color=BG,ha="center",va="center",fontsize=8,weight="bold")
        rows.append(("ADC",x,end*1000,str(q.matrix[0]),detail))
    for a in axs:
        a.axvline(t["rf_center_s"]*1000,color=RF,ls=":",lw=.75)
        for te in q.te_ms:a.axvline(t["rf_center_s"]*1000+te,color=MARK,ls="--",lw=.8,alpha=.8)
    for k,te in enumerate(q.te_ms):
        if len(q.te_ms)<=8:
            axs[0].text(t["rf_center_s"]*1000+te,.97,f"TE{k+1 if len(q.te_ms)>1 else ''} {te:g}",transform=axs[0].get_xaxis_transform(),ha="center",va="top",color=MARK,fontsize=8)
    title=("MP2RAGE · "+("INV2" if view["mode"]=="INV2 kernel" else "INV1")+" GRE kernel") if view["mp"] else q.family+(" · 2D" if q.is_2d else " · 3D")
    line="single-shot ky train" if q.family=="EPI" else f"ky {view['ky']:+d} / kz {view['kz']:+d}"
    axs[0].set_title(f"{title}  |  TR {q.tr_ms:g} ms  |  {line}",loc="left",color=FG,fontsize=10,pad=8)
    ax.set_xlabel("Time from repetition start (ms)",color=FG,fontsize=9)
    limit=full if view["mode"]=="Full TR" else min(full,max(stop*1.04,stop+.0002))
    axs[-1].set_xlim(0,max(limit*1000,.1))
    if t["errors"]:axs[0].set_title("INVALID TIMING",loc="right",color="#ffaaaa",fontsize=9)
    return sorted(rows,key=lambda x:x[1])
