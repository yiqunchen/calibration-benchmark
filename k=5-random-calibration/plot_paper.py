"""Reproduce the K=5 paper figures from saved replication-level outputs.

No bootstrap fits or posterior sampling are run. Derived summaries and PDFs
are generated locally from the ten losslessly compressed scenario files.
"""
from pathlib import Path
import hashlib
import json
import os
import argparse
import gzip
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "k5-paper-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter, LogLocator, NullLocator
from PIL import Image, ImageDraw
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "figures"
SUMMARY = HERE / "derived"
PREVIEW = SUMMARY / "previews"
WRITE_PREVIEWS = False
METHODS = ["CC", "Labels", "PPI", "CCC", "Shrinkage-CCC", "MLE", "Bayes", "Shrinkage-Bayes", "BMP"]
LABELS = ["CC", "Calibration\nproportions", "PPI", "GAC", "GAC with\nshrinkage", "MLE",
          "Bayesian\nquantification", "Bayesian quantification\nwith shrinkage", "GAC with posterior\npropagation"]
NAMES = dict(zip(METHODS, [s.replace("\n", " ") for s in LABELS]))
SCENARIOS = {
    "S1": ("matched/balanced_good.csv.gz", "balanced_good"),
    "S2": ("matched/skewed_good.csv.gz", "skewed_good"),
    "S3": ("matched/sparse_good.csv.gz", "sparse_good"),
    "S4": ("matched/skewed_weak.csv.gz", "skewed_weak"),
    "S5": ("matched/sparse_weak.csv.gz", "sparse_weak"),
    "S6": ("matched/skewed_asymmetric.csv.gz", "skewed_asymmetric"),
    "S7": ("matched/sparse_asymmetric.csv.gz", "sparse_asymmetric"),
    "T1": ("label_shift/sparse_and_skewed_good.csv.gz", "sparse_and_skewed_good"),
    "T2": ("label_shift/sparse_and_skewed_weak.csv.gz", "sparse_and_skewed_weak"),
    "T3": ("label_shift/sparse_and_skewed_asymmetric.csv.gz", "sparse_and_skewed_asymmetric"),
}
CONFIGS = {"C1": (5000,1000), "C2": (5000,500), "C3": (5000,100), "C4": (500,1000), "C5": (500,500)}
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
MARKERS = ["o", "s", "^", "D"]
FIGURES = []
BOX_SUMMARIES = []
MATCHED_GROUPS = [("good", "Good classifier", ["S1", "S2", "S3"]),
                  ("weak", "Weak classifier", ["S4", "S5"]),
                  ("asymmetric", "Asymmetric classifier", ["S6", "S7"])]
REPLICATION_CACHE = {}


def summarize():
    overall, classes, sources = [], [], []
    for sid, (filename, scenario) in SCENARIOS.items():
        path = DATA / filename
        rep_blocks = []
        raw = gzip.decompress(path.read_bytes())
        digest = hashlib.sha256(raw).hexdigest()
        manifest_path = DATA.parent / "data_manifest.json"
        if manifest_path.exists():
            expected = {item["file"]: item for item in json.loads(manifest_path.read_text())["files"]}
            assert digest == expected[filename]["sha256"], (sid, "raw output checksum")
        d = pd.read_csv(path, low_memory=False)
        assert len(d)==225000 and set(d.scenario)=={scenario} and set(d.method)==set(METHODS)
        assert not d.duplicated(["N","m_calibration","rep","method","class"]).any()
        sources.append({"scenario":sid,"path":str(path.relative_to(DATA)),"sha256":digest})
        for (n,m,method),g in d.groupby(["N","m_calibration","method"]):
            g=g.sort_values(["rep","class"])
            assert np.array_equal(g.rep.unique(),np.arange(1000))
            assert g.groupby("rep").size().eq(5).all()
            est,truth,lo,hi=[g[k].to_numpy().reshape(1000,5) for k in ["estimate","p_true","ci_low","ci_high"]]
            flags=g.interval_available.to_numpy().reshape(1000,5)
            point=np.isfinite(est).all(1)
            valid=(flags & np.isfinite(lo) & np.isfinite(hi) & (lo<=hi)).all(1)
            err=est-truth
            l1=np.abs(err).sum(1)
            cov=((lo<=truth)&(truth<=hi)).mean(1)
            width=(hi-lo).mean(1)
            config=next(c for c,pair in CONFIGS.items() if pair==(n,m))
            row=dict(scenario=sid,configuration=config,N=int(n),m=int(m),method=method,name=NAMES[method],
                     n_rep=1000,n_point=int(point.sum()),n_interval=int(valid.sum()),
                     mean_l1=l1[point].mean(),vector_rmse=np.sqrt(np.square(err[point]).sum(1).mean()),
                     coverage=100*cov[valid].mean() if valid.any() else np.nan,
                     mean_width=width[valid].mean() if valid.any() else np.nan,
                     point_availability=100*point.mean(),interval_availability=100*valid.mean(),
                     l1_mcse=l1[point].std(ddof=1)/np.sqrt(point.sum()),
                     coverage_mcse=100*cov[valid].std(ddof=1)/np.sqrt(valid.sum()) if valid.sum()>1 else np.nan)
            overall.append(row)
            rep_blocks.append(pd.DataFrame(dict(
                N=n, m_calibration=m, method=method, rep=np.arange(1000),
                point_available=point, interval_available=valid,
                l1_error=np.where(point,l1,np.nan),
                coverage_fraction=np.where(valid,cov,np.nan),
                mean_width=np.where(valid,width,np.nan))))
            for i in range(5):
                classes.append(dict(scenario=sid,configuration=config,method=method,name=NAMES[method],class_id=i+1,
                                    bias=err[point,i].mean(),rmse=np.sqrt(np.square(err[point,i]).mean()),
                                    coverage=100*((lo[valid,i]<=truth[valid,i])&(truth[valid,i]<=hi[valid,i])).mean() if valid.any() else np.nan,
                                    mean_width=(hi[valid,i]-lo[valid,i]).mean() if valid.any() else np.nan,n_point=int(point.sum()),n_interval=int(valid.sum())))
        REPLICATION_CACHE[sid] = pd.concat(rep_blocks,ignore_index=True)
    frame=pd.DataFrame(overall)
    frame.to_csv(SUMMARY/"overall_summary.csv",index=False)
    pd.DataFrame(classes).to_csv(SUMMARY/"classwise_summary.csv",index=False)
    return frame,sources


def style():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":11,
        "axes.labelsize":10,"xtick.labelsize":9,"ytick.labelsize":10,
        "pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
        "axes.linewidth":.5,"xtick.major.width":.5,"ytick.major.width":.5,
        "savefig.facecolor":"white"})


def save(fig,stem):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for ax in fig.axes:
        for text in ax.get_yticklabels():
            if text.get_visible() and text.get_text():
                assert text.get_window_extent(renderer).x0>=0,(stem,text.get_text(),"clipped method label")
        for text in ax.get_children():
            if isinstance(text,matplotlib.text.Text) and text.get_visible() and text.get_text():
                bounds=text.get_window_extent(renderer)
                assert bounds.y1<=fig.bbox.y1+1,(stem,text.get_text(),"clipped title")
    for legend in fig.legends:
        for ax in fig.axes:
            if ax.title.get_text():
                assert not legend.get_window_extent(renderer).overlaps(ax.title.get_window_extent(renderer)),(stem,"legend overlaps column heading")
    fig.savefig(OUT/f"{stem}.pdf",metadata={"Title":stem.replace('_',' '),"Creator":"K=5 saved-output figure builder"})
    if WRITE_PREVIEWS:fig.savefig(PREVIEW/f"{stem}.png",dpi=155)
    FIGURES.append(stem)
    plt.close(fig)


def replication_values(sid,config,method,metric):
    """Replication statistics, retaining the same complete cases as summaries."""
    n,m=CONFIGS[config]
    d=REPLICATION_CACHE[sid]
    cell=d[(d.N==n)&(d.m_calibration==m)&(d.method==method)]
    assert len(cell)==1000 and cell.rep.nunique()==1000
    available=cell.point_available if metric=="mean_l1" else cell.interval_available
    name={"mean_l1":"l1_error","coverage":"coverage_fraction","mean_width":"mean_width"}[metric]
    values=cell.loc[available,name].to_numpy(dtype=float)
    assert np.isfinite(values).all()
    return values*(100 if metric=="coverage" else 1)


def comparison(frame,stem,title,groups,legend_handles,legend_columns):
    """Boxplots across replications; mean L1 log scale, other axes linear."""
    fig,axes=plt.subplots(2,3,figsize=(6.5,7.5),sharey=True)
    fig.subplots_adjust(left=.245,right=.990,bottom=.065,top=.800,hspace=.20,wspace=.30)
    title=title.replace(": sparse target,", "\nSparse target;")
    fig.suptitle(title,x=.245,y=.990,ha="left",fontsize=10.5,weight="bold")
    fig.legend(handles=legend_handles,loc="upper left",bbox_to_anchor=(.228,.915),
               ncol=legend_columns,frameon=False,fontsize=8.5,columnspacing=.8,
               handletextpad=.4,labelspacing=.6)
    metrics=[("mean_l1","$L_1$ error"),("coverage","Coverage (%)"),("mean_width","Mean width")]
    limits={metric:0. for metric,_ in metrics}
    l1_lower=np.inf
    for r,(group_title,conditions) in enumerate(groups):
        axes[r,0].text(0,1.040,group_title,transform=axes[r,0].transAxes,
                       ha="left",va="bottom",fontsize=9.2,weight="bold")
        offsets=np.linspace(-.28,.28,len(conditions))
        for j,(metric,heading) in enumerate(metrics):
            ax=axes[r,j]
            if r==0:ax.set_title(heading,fontsize=9,loc="left",pad=27)
            for row in range(9):
                if row%2==0:ax.axhspan(row-.48,row+.48,color="#F2F4F6",zorder=0)
            for i,(sid,config,color,marker) in enumerate(conditions):
                table=frame[(frame.scenario==sid)&(frame.configuration==config)].set_index("method").loc[METHODS]
                stats=[];means=[];positions=[]
                for row,method in enumerate(METHODS):
                    values=replication_values(sid,config,method,metric)
                    if not len(values):
                        ax.text(.45,row+offsets[i],"n.a.",transform=ax.get_yaxis_transform(),
                                ha="center",va="center",fontsize=7,color=color)
                        continue
                    q05,q25,q50,q75,q95=np.quantile(values,[.05,.25,.50,.75,.95])
                    mean=values.mean()
                    assert np.isclose(mean,table.loc[method,metric],rtol=1e-9,atol=1e-10),(sid,config,method,metric)
                    expected=table.loc[method,"n_point" if metric=="mean_l1" else "n_interval"]
                    assert len(values)==expected,(sid,config,method,metric,"availability")
                    stats.append(dict(med=q50,q1=q25,q3=q75,whislo=q05,whishi=q95,fliers=[]))
                    means.append(mean);positions.append(row+offsets[i])
                    limits[metric]=max(limits[metric],float(q95),float(mean))
                    if metric=="mean_l1":
                        assert q05>0 and mean>0,"Displayed log-scale statistics must be positive."
                        l1_lower=min(l1_lower,float(q05),float(mean))
                    BOX_SUMMARIES.append(dict(figure=stem,scenario=sid,configuration=config,method=method,
                                              metric=metric,n=len(values),mean=mean,q05=q05,q25=q25,
                                              median=q50,q75=q75,q95=q95,zero_values=int((values==0).sum())))
                if stats:
                    ax.bxp(stats,positions=positions,widths=.23,orientation="horizontal",patch_artist=True,
                           showfliers=False,manage_ticks=False,
                           boxprops=dict(facecolor=color,edgecolor=color,alpha=.38,linewidth=.75),
                           medianprops=dict(color="#222222",linewidth=.9),
                           whiskerprops=dict(color=color,linewidth=.8),
                           capprops=dict(color=color,linewidth=.8))
                    ax.scatter(means,positions,marker=marker,c=color,s=15,edgecolors="white",
                               linewidths=.25,zorder=4)
            ax.set_ylim(8.65,-.65)
            ax.set_yticks(np.arange(9),LABELS)
            for label in ax.get_yticklabels():label.set_linespacing(.95)
            ax.tick_params(axis="y",length=0,pad=5,labelleft=j==0,labelsize=8.5)
            ax.spines['left'].set_visible(False)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=3))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:g}"))
            ax.tick_params(axis="x",labelsize=8)
            ax.grid(axis="x",color="#DDE1E5",linewidth=.5,zorder=0)
    for j,(metric,_) in enumerate(metrics):
        for ax in axes[:,j]:
            if metric=="coverage":
                ax.set_xlim(-4,104);ax.set_xticks([0,50,100])
                ax.axvline(95,color="#666666",linestyle=(0,(3,2)),linewidth=.8,zorder=2)
            elif metric=="mean_l1":
                ax.set_xscale("log")
                ax.set_xlim(l1_lower/1.15,limits[metric]*1.15)
                ax.xaxis.set_major_locator(LogLocator(base=10,subs=[1,3]))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:g}"))
                ax.xaxis.set_minor_locator(NullLocator())
                if ax is axes[-1,j]:ax.set_xlabel("Log scale",fontsize=8,color="#555555")
            else:ax.set_xlim(0,limits[metric]*1.10)
    save(fig,stem)


def overview(frame,stem,sids,metrics,panel_title=None):
    n=len(metrics)
    compact=panel_title is not None
    if compact:
        fig,axes=plt.subplots(n,1,figsize=(6.5,2.45*n+.50),squeeze=False)
        fig.subplots_adjust(left=.26,right=.945,bottom=.055,top=.89 if n==2 else .90,hspace=.50 if n==2 else .45)
        fig.suptitle(panel_title,x=.26,y=.99,ha="left",fontsize=10,weight="bold")
    else:
        fig,axes=plt.subplots(n,1,figsize=(8.8,3.32*n+.45),squeeze=False)
        fig.subplots_adjust(left=.33,right=.945,bottom=.065,top=.90 if n==2 else .94,hspace=.38)
    for pos,(metric,title,kind) in enumerate(metrics):
        ax=axes[pos,0]
        cols=[(s,c) for s in sids for c in CONFIGS]
        values=np.array([[frame[(frame.scenario==s)&(frame.configuration==c)&(frame.method==method)].iloc[0][metric]
                          for s,c in cols] for method in METHODS])
        if kind in {"error","width"}:
            norm,cmap=Normalize(0,float(frame[metric].max())*1.02),"viridis_r"
        elif metric=="coverage":norm,cmap=TwoSlopeNorm(vmin=0,vcenter=95,vmax=100),"RdBu_r"
        else:norm,cmap=Normalize(0,100),"cividis"
        color_map=plt.get_cmap(cmap).copy();color_map.set_bad('#D8D8D8')
        im=ax.imshow(np.ma.masked_invalid(values),aspect="auto",interpolation="nearest",norm=norm,cmap=color_map)
        ax.set_yticks(np.arange(9),LABELS if compact else [NAMES[m] for m in METHODS])
        ax.tick_params(axis="y",length=0,pad=6,labelsize=7 if compact else 8.6)
        if compact:
            for label in ax.get_yticklabels():label.set_linespacing(.95)
        if len(sids)<=3:
            ax.set_xticks(np.arange(len(cols)),[c for s,c in cols])
        else:
            ax.set_xticks(np.arange(len(sids))*5+2,["C1-C5"]*len(sids))
        ax.tick_params(axis="x",length=0,labelsize=7 if compact else 8.5)
        ax.set_title(title,loc="left",fontsize=9 if compact else 11,pad=23)
        for j,s in enumerate(sids):
            ax.text(j*5+2,1.012,s,transform=ax.get_xaxis_transform(),ha="center",va="bottom",fontsize=8 if compact else 9.5,weight="semibold")
            if j:ax.axvline(j*5-.5,color="white",linewidth=2.5)
        if len(sids)<=3:
            ax.set_xticks(np.arange(-.5,len(cols),1),minor=True)
            ax.set_yticks(np.arange(-.5,9,1),minor=True)
            ax.grid(which="minor",color="white",linewidth=.4,alpha=.85)
            ax.tick_params(which="minor",length=0)
            for r in range(9):
                for c in range(len(cols)):
                    v=values[r,c]
                    text="n.a." if not np.isfinite(v) else (f"{v:.3f}" if kind in {"error","width"} else ("100" if metric=="interval_availability" and v==100 else f"{v:.1f}"))
                    luminance=norm(v)
                    color="white" if (kind in {"error","width"} and luminance>.55) or (metric=="coverage" and abs(luminance-.5)>.32) or (metric=="interval_availability" and luminance<.4) else "#151515"
                    ax.text(c,r,text,ha="center",va="center",fontsize=(6.6 if len(sids)==3 else 8) if compact else 8.2,color=color)
        bar=fig.colorbar(im,ax=ax,pad=.016,fraction=.024)
        if kind in {"error","width"}:
            bar.locator=MaxNLocator(nbins=4,min_n_ticks=3)
            bar.update_ticks()
            bar.ax.minorticks_off()
        elif metric=="coverage":bar.set_ticks([0,50,95,100])
        else:bar.set_ticks([0,50,100])
        bar.ax.tick_params(labelsize=7 if compact else 8,length=2)
    save(fig,stem)


def contact_sheet():
    thumbs=[]
    for stem in FIGURES:
        image=Image.open(PREVIEW/f"{stem}.png").convert("RGB")
        image.thumbnail((900,1000))
        canvas=Image.new("RGB",(930,1050),"white")
        canvas.paste(image,((930-image.width)//2,30))
        ImageDraw.Draw(canvas).text((12,8),stem,fill="black")
        thumbs.append(canvas)
    sheet=Image.new("RGB",(930*3,1050*((len(FIGURES)+2)//3)),"#DADADA")
    for i,img in enumerate(thumbs):sheet.paste(img,((i%3)*930,(i//3)*1050))
    sheet.save(PREVIEW/"contact_sheet.png")


def main():
    global DATA, OUT, SUMMARY, PREVIEW, WRITE_PREVIEWS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=DATA)
    parser.add_argument("--output-dir",type=Path,default=OUT,help="PDF output directory")
    parser.add_argument("--summary-dir",type=Path,default=SUMMARY)
    parser.add_argument("--previews",action="store_true",help="Also save PNG previews and a contact sheet")
    args=parser.parse_args()
    DATA=args.data_dir.resolve();OUT=args.output_dir.resolve();SUMMARY=args.summary_dir.resolve()
    PREVIEW=SUMMARY/"previews";WRITE_PREVIEWS=args.previews
    OUT.mkdir(parents=True,exist_ok=True);SUMMARY.mkdir(parents=True,exist_ok=True)
    if WRITE_PREVIEWS:PREVIEW.mkdir(parents=True,exist_ok=True)
    style();frame,sources=summarize()
    classifier_handles=[Line2D([],[],color=COLORS[i],marker=MARKERS[i],linestyle="none",markersize=4,
                               label=label) for i,label in enumerate(["Good","Weak","Asymmetric"])]
    classifier_groups=[]
    for title,sids in [("Matched prevalences",["S3","S5","S7"]),("Label shift",["T1","T2","T3"])]:
        classifier_groups.append((title,[(sid,config,COLORS[i],marker) for i,sid in enumerate(sids)
                                        for config,marker in [("C1",MARKERS[i])]]))
    comparison(frame,"k5_classifier_comparison","Classifier comparison: sparse target, N = 5000, m = 1000",
               classifier_groups,classifier_handles,3)
    size_handles=[Line2D([],[],color=COLORS[i],marker=MARKERS[i],linestyle="none",markersize=4,
                        label=f"m = {m}") for i,m in enumerate([1000,500,100])]
    size_groups=[(title,[(sid,config,COLORS[i],MARKERS[i]) for i,config in enumerate(["C1","C2","C3"])])
                 for title,sid in [("Matched prevalences","S3"),("Label shift","T1")]]
    comparison(frame,"k5_calibration_size","Calibration size: sparse target, good classifier, N = 5000",
               size_groups,size_handles,3)
    pd.DataFrame(BOX_SUMMARIES).to_csv(SUMMARY/"boxplot_summary.csv",index=False)
    accuracy=[("mean_l1","Mean $L_1$ error (linear color scale)","error"),
              ("vector_rmse","Vector RMSE (linear color scale)","error")]
    inference=[("coverage","Mean marginal coverage (%)","percent"),
               ("mean_width","Mean interval width (linear color scale)","width"),
               ("interval_availability","Complete interval sets available (%)","percent")]
    for suffix,title,sids in MATCHED_GROUPS:
        overview(frame,f"k5_matched_accuracy_{suffix}",sids,accuracy,title)
    for suffix,title,sids in MATCHED_GROUPS:
        overview(frame,f"k5_matched_intervals_{suffix}",sids,inference,title)
    overview(frame,"k5_shift_accuracy",list(SCENARIOS)[7:],accuracy)
    overview(frame,"k5_shift_intervals",list(SCENARIOS)[7:],inference)
    if WRITE_PREVIEWS:contact_sheet()
    meta=dict(
        sources=sources,methods=NAMES,summary_rows=len(frame),class_summary_rows=2250,
        implementation_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                               for name in ["multi_matched.py","multi_class_transfer.py","plot_paper.py"]},
        main_figure_design={"k5_classifier_comparison":{"matched":["S3","S5","S7"],"label_shift":["T1","T2","T3"],"configurations":["C1"]},
                           "k5_calibration_size":{"matched":["S3"],"label_shift":["T1"],"configurations":["C1","C2","C3"]}},
        main_plot_type="Replication boxplots: quartile boxes, medians, 5th--95th percentile whiskers, mean markers; outliers omitted",
        appendix_matched_panels={suffix:sids for suffix,title,sids in MATCHED_GROUPS},
        main_axis_scales={"mean_l1":"log","coverage":"linear","mean_width":"linear"},
        interval_policy="Retain all five recorded flags with finite ordered endpoints, including endpoints outside [0,1]. Exclude point and interval failures separately.",
        simulations_rerun=False,
        saved_output_note="The saved paper outputs predate the latest strengthened label-shift MLE optimizer. Plotting does not refit any method.",
        figures=[str(OUT/f"{stem}.pdf") for stem in FIGURES],
        matplotlib=matplotlib.__version__,numpy=np.__version__,pandas=pd.__version__)
    (SUMMARY/"figure_manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(f"Computed {len(frame)} overall summaries from verified raw outputs and generated {len(FIGURES)} PDFs.")
    print(frame[(frame.configuration=='C3') & frame.method.isin(['CCC','MLE','Bayes','Shrinkage-Bayes','PPI','BMP'])][
        ['scenario','method','mean_l1','coverage','mean_width','n_point','n_interval']].to_string(index=False))


if __name__=='__main__':main()
