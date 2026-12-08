from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import json
import numpy as np

HERE=Path(__file__).resolve().parent

def read(p): return json.loads(p.read_text(encoding="utf-8-sig"))

def write_fig(results):
    w,h=1630,1060
    canvas=Image.new("RGB",(w,h),"#f2f5f8")
    draw=ImageDraw.Draw(canvas)
    face=lambda size:ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",size)
    draw.text((28,15),"长视频在线回放 · YOLO 从取帧到发布的延迟",font=face(34),fill="#182f41")
    draw.text((28,64),"按原帧率解码，每秒评估 5 帧。纵轴为对数刻度。越过 200 ms 线即超过一个采样周期。",font=face(20),fill="#38556d")
    hues={"solo":"#2569b9","async":"#d05225"}
    for idx,src in enumerate(("fixed","mobile")):
        y=128+idx*449
        plot=(126,y+72,1588,y+340)
        title="固定视角厨房作业" if src=="fixed" else "移动第一视角厨房"
        draw.text((26,y-3),title,font=face(25),fill="#1b3447")
        def py(millis):
            return plot[3]-(np.log10(max(1,millis))/np.log10(1000))*(plot[3]-plot[1])
        def px(s): return plot[0]+(plot[2]-plot[0])*s/60
        for tick in (0,10,20,30,40,50,60):
            a=px(tick)
            draw.line((a,plot[1],a,plot[3]),fill="#d9e0e7",width=1)
            draw.text((a,plot[3]+5),str(tick),font=face(15),fill="#38556d",anchor="mt")
        for v in (1,10,100,200,1000):
            b=py(v)
            draw.line((plot[0],b,plot[2],b),fill="#a04f55" if v==200 else "#d9e0e7",width=2 if v==200 else 1)
            draw.text((plot[0]-8,b),f"{v} ms",font=face(16),fill="#38556d",anchor="rm")
        for mode in ("solo","async"):
            series=results[f"{src}_{mode}"]["frames"]
            ypoints=[(px(r["planned_at_s"]),py(r["pipeline_ms"])) for r in series]
            color=hues[mode]
            draw.line(ypoints,fill=color,width=2)
            summary=results[f"{src}_{mode}"]["pipeline_ms"]
            finished=results[f"{src}_{mode}"]["counts"]["deadline_met"]
            end=len(series)
            x=28 if mode=="solo" else 690
            label="YOLO 单跑" if mode=="solo" else "YOLO + 后台 Qwen"
            draw.text((x,y+28),f"{label}  P50 {summary['p50']:.1f} ms · P95 {summary['p95']:.1f} ms · {finished}/{end} 按时",
                      font=face(19),fill=color)
        draw.text((850,plot[3]+38),"片段内时间（秒）",font=face(15),fill="#38556d",anchor="mt")
    canvas.save(HERE/"长视频延迟实测.jpg",quality=94)

if __name__=="__main__":
    data=read(HERE/"sustained_results.json")
    assert data["stage"]=="complete"
    write_fig(data["results"])
