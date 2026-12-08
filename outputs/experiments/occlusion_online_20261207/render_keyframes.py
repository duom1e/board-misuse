"""Make a quick visual review of corrected regions without showing speculative scores."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from score_qwen_comparison import OUT, PREV, read


def main():
    q=read(PREV/"white_return_qwen.json")["rows"]
    m=read(PREV/"white_return_keyframes.json")["sets"]["white_return"]["keyframes"]
    references=read(PREV/"annotations/white_reentry_labels.json")["cases"][0]["labels"]
    steel_q=read(PREV/"supplement_qwen_predictions.json")["rows"]
    steel_m=read(PREV/"supplement_qwen_keyframes.json")["sets"]["real_steel_occluder_review"]["keyframes"]
    small=read(OUT/"qwen_2b_comparison.json")["rows"]
    width,length=1550,440
    canvas=Image.new("RGB",(width,length),"#f3f6f8")
    draw=ImageDraw.Draw(canvas)
    face="C:/Windows/Fonts/msyh.ttc"
    header=ImageFont.truetype(face,25)
    caption=ImageFont.truetype(face,17)
    draw.text((18,10),"案板重入与真实遮挡   绿框：人工范围   蓝框：4B 完整提示   橙框：2B 仅案板",font=header,fill="#193443")
    categories=[("white",4266,"白板出画"),("white",4314,"白板部分重入"),("white",4332,"白板清楚重入"),("steel",10464,"钢盆遮挡下板仍在位")]
    for i,(key,f,name) in enumerate(categories):
        image=m if key=="white" else steel_m
        src=next(row for row in image if row["frame"]==f)
        image4=(q if key=="white" else steel_q)
        row4=next(row for row in image4 if row["frame"]==f and row["case"]==("white_return" if key=="white" else "real_steel_occluder_review"))
        row2=next(row for row in small if row["frame"]==f and row["mode"]=="compact" and row["case"]==row4["case"])
        with Image.open(PREV/src["image"]) as raw:
            photo=raw.convert("RGB")
        vis=ImageDraw.Draw(photo)
        if key=="white":
            gt=next(row.get("visible_bounding_box_xyxy") for row in references if row["frame"]==f)
            if gt:
                vis.rectangle(gt,outline="#2eea70",width=5)
        for row,color in ((row4.get("pixel_boxes",{}).get("boards",[]),"#219cee"),(row2.get("boards",[]),"#ff964c")):
            for box in row:
                vis.rectangle((max(2,box[0]),max(2,box[1]),min(photo.width-3,box[2]),min(photo.height-3,box[3])),outline=color,width=4)
        photo.thumbnail((365,260))
        x=18+i*385
        canvas.paste(photo,(x,110))
        draw.text((x,345),f"{name}  F{f}",font=caption,fill="#18313f")
    draw.text((18,398),"此图使用已复核的开发录像，钢盆图只评在位状态，缺少完整板体几何标签。",font=caption,fill="#334757")
    canvas.save(OUT/"出画与重入关键帧复核.jpg",quality=94)


if __name__=="__main__":
    main()
