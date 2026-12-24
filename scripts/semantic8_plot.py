"""Render figure 8 from exported values, no model access. Needs Pillow and a CJK font."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

from PIL import Image, ImageDraw, ImageFont


def main(font):
    folder = Path("artifacts/course_final")
    with (folder/"figures.csv").open(encoding="utf8") as f:
        values = [r for r in csv.DictReader(f) if r["panel"].startswith("8")]
    picture = Image.new("RGB",(2220,1330),"white")
    g = ImageDraw.Draw(picture)
    ink, grey, blue, accent = "#122F43","#4B6271","#08766E","#AB481C"

    def label(x,y,txt,pt=30,color=ink,align="lm"):
        g.text((x,y),txt,font=ImageFont.truetype(font,pt),fill=color,anchor=align)

    label(55,62,"SDMix 逐项消融    /    六项重建任务的准确率",48)
    label(55,138,"每个种子先等权平均各方向，再汇总三个种子。横线为样本标准差，圆点为重建均值，菱形为论文图 8 近似读数。",30,grey)
    titles = ["SHAR 跨人","DSADS 跨人","PAMAP2 跨人","USC-HAD 跨人","四库留一","DSADS 跨位置"]
    for i,title in enumerate(titles):
        x,y = 55+(i%3)*720,235+(i//3)*494
        panel = "8"+"abcdef"[i]
        label(x,y,panel+"   "+title,36,ink)
        def axis(v):
            return x+173+v*2.95
        for v in [0,25,50,75,100]:
            g.line((axis(v),y+80,axis(v),y+390),fill="#D6E0E3",width=2)
            label(axis(v),y+53,str(v),24,grey,"mm")
        label(x+590,y+53,"均值 ± SD (%)",24,grey,"mm")
        for j,method in enumerate(["DeepAll","Mixup","Semantic","SDMix"]):
            rows = [r for r in values if r["panel"]==panel and r["setting"]==method]
            assert len(rows)==3 and {r["seed"] for r in rows}=={"7","17","27"}
            points = [float(r["percent"]) for r in rows]
            mu,sd,ref = mean(points),stdev(points),float(rows[0]["approximate_pct"])
            h = y+116+80*j
            label(x,h,method,29,blue if method=="Semantic" else ink)
            g.line((axis(mu-sd),h-7,axis(mu+sd),h-7),fill=blue,width=5)
            for v in [mu-sd,mu+sd]:
                g.line((axis(v),h-17,axis(v),h+3),fill=blue,width=3)
            g.ellipse((axis(mu)-8,h-15,axis(mu)+8,h+1),fill=blue)
            a = axis(ref)
            g.polygon([(a-9,h+13),(a,h+4),(a+9,h+13),(a,h+22)],fill=accent)
            label(x+592,h,f"{mu:.2f} ± {sd:.2f}",25,ink,"mm")
    label(55,1243,"数据来源    Lu 等（2022）第 16 页图 8 与 artifacts/course_final/figures.csv。论文读数来自图形，可能与表 4–6 的印刷均值不同。",27,grey)
    label(55,1290,"Semantic 仅校正混合标签并采用交叉熵。SDMix 在该机制上使用大间隔损失。训练预算和源验证选点规则按任务固定。",27,grey)
    picture.save(folder/"figure8.png",dpi=(300,300))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--font",default="C:/Windows/Fonts/msyh.ttc")
    main(p.parse_args().font)
