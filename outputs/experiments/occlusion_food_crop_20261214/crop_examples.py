"""Render native manual/proposal box examples for changed matches."""

import cv2
from PIL import Image, ImageDraw, ImageFont, ImageOps

from food_crop import HERE, ROOT, load_truth, read


def font(size):
    return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",size)


def load_image(source, frame):
    cap=cv2.VideoCapture(str(ROOT/source["project_relative_path"]))
    try:
        assert cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
        ok,bgr=cap.read()
        assert ok
        return Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def labelled(draw, scale, offset, box, color, name):
    x0,y0=offset
    b=[round(v*scale+(x0 if i%2==0 else y0)) for i,v in enumerate(box)]
    draw.rectangle(b,outline=color,width=3)
    draw.text((b[0]+6,max(0,b[1]-21)),name,font=font(15),fill=color,stroke_width=2,stroke_fill="#17202a")


def render():
    items=[]
    for cohort in ("development","transfer"):
        file=HERE/f"{cohort}_crop_scores.json"
        if not file.is_file():
            continue
        d=read(file)
        _,sources,_=load_truth(cohort)
        whole={(r["video"],r["frame"],r["target_id"]):r for r in d["targets"] if r["arm"]=="whole" and r["budget"]=="fixed3"}
        compare="whole_all" if cohort=="development" else "whole_center"
        observed=[r for r in d["targets"] if r["arm"]==compare and r["budget"]=="fixed3"
                  and r["matched"]!=whole[r["video"],r["frame"],r["target_id"]]["matched"]]
        if observed:
            for row in (observed[:2] if cohort=="development" else observed[:4]):
                old=whole[row["video"],row["frame"],row["target_id"]]
                items.append((cohort,row,old,sources[row["video"]]))
    if not items:
        return
    width=1260
    height=270
    panel=Image.new("RGB",(width,76+height*len(items)),"#182332")
    draw=ImageDraw.Draw(panel)
    draw.text((24,17),"分区裁剪前后的候选名额变化",font=font(29),fill="#ffffff")
    draw.text((25,53),"绿框为人工目标，橙框为匹配的模型候选。左右两图比较同一帧。",font=font(16),fill="#c4d2e3")
    for k,(cohort,row,old,meta) in enumerate(items):
        y=80+height*k
        cohort_name="开发" if cohort=="development" else "迁移"
        line=f"{cohort_name}  {row['video']}  第 {row['frame']} 帧  {row['target_id'].rsplit(':',1)[-1]}"
        draw.text((25,y+7),line,font=font(17),fill="#e0eafa")
        original=load_image(meta,row["frame"])
        thumb=ImageOps.contain(original,(585,206))
        scale=thumb.width/original.width
        alternative="全图和五处裁剪" if cohort=="development" else "全图和中心裁剪"
        for j,(name,model) in enumerate((("只用全图",old),(alternative,row))):
            x=26+j*615
            ox=x+(585-thumb.width)//2
            oy=y+54+(206-thumb.height)//2
            draw.text((x,y+31),name+("  命中" if model["matched"] else "  漏检"),font=font(16),fill="#f0f3f4")
            panel.paste(thumb,(ox,oy))
            labelled(draw,scale,(ox,oy),row["annotation_box"],"#85ef9d","目标")
            if model["proposal"]:
                labelled(draw,scale,(ox,oy),model["proposal"]["box"],"#ff9d59","候选")
    panel.save(HERE/"裁剪候选对照.jpg",quality=91)


if __name__=="__main__":
    render()
