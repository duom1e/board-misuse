"""Draw a numeric-only overview from the completed localization and relation replays."""
from pathlib import Path
import json

from PIL import Image, ImageDraw, ImageFont

OUT=Path(__file__).resolve().parent


def read(name):
    return json.loads((OUT/name).read_text(encoding="utf-8-sig"))


def main():
    sc=read("scale_crop_results.json")["models"]["candidate"]["metrics"]
    ca=read("cached_recovery_ablation.json")["models"]["candidate"]["methods"]
    co=read("contact_geometry_replay.json")["stats"]
    poster=Image.new("RGB",(1350,842),"#f3f6f8")
    d=ImageDraw.Draw(poster)
    def font(px):
        return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",px)
    def txt(x,y,val,size=21,color="#1d3c50"):
        d.text((x,y),val,font=font(size),fill=color)
    txt(28,18,"案板定位与食材接触 · 开发样例对照",34,"#152d3e")
    txt(28,77,"冻结候选 YOLO · 置信度 0.25 · 正例取最高分框，IoU ≥ 0.50",20)
    d.rounded_rectangle((20,118,1330,513),radius=14,fill="#ffffff")
    txt(740,139,"定位命中 / 83",20,"#166449")
    txt(1004,139,"无板误报 / 69",20,"#9d3829")
    methods=[("640 整帧",sc,"global_640"),("960 整帧",sc,"global_960"),
             ("1280 整帧",sc,"global_1280"),("640 未给合格框时补跑 960",ca,"fallback_640_960"),
             ("640 未给合格框时运行重叠裁剪",sc,"fallback_640")]
    for idx,(title,data,key) in enumerate(methods):
        row=data[key]["0.25"]["all"]
        y=197+59*idx
        hits,fp=row["top_iou50"],row["negative_with_report"]
        txt(47,y,title)
        txt(729,y,f"{hits} / 83",22,"#166449")
        txt(1010,y,f"{fp} / 69",22,"#9d3829")
        d.rectangle((805,y+7,805+7*hits,y+25),fill="#368777")
        if fp:
            d.rectangle((1086,y+7,1086+23*fp,y+25),fill="#ce7567")
        if idx!=len(methods)-1:
            d.line((45,y+44,1280,y+44),fill="#dce6ec")
    txt(28,544,"容器遮挡场景 · 人工提供食材框与案板框",26)
    d.rounded_rectangle((20,593,1330,781),radius=14,fill="#ffffff")
    txt(694,610,"直接触板提示 / 6",20,"#166449")
    txt(1016,610,"容器隔离误报 / 5",20,"#9d3829")
    groups=[("只看食材与案板重叠","manual_board_only"),("加入 Qwen 容器框","manual_board_qwen_container")]
    for idx,(title,key) in enumerate(groups):
        row=co[key]
        hits=row["direct"]["outcomes"]["true_board_candidate"]
        fp=row["container_over_board"]["outcomes"].get("false_board_candidate",0)
        y=660+51*idx
        txt(47,y,title)
        txt(710,y,f"{hits} / 6",22,"#166449")
        txt(1040,y,f"{fp} / 5",22,"#9d3829")
    txt(28,795,"重复开发来源及特例试标，结果用于定位故障和核对规则。",18)
    poster.save(OUT/"定位和接触证据对照.jpg",quality=94)


if __name__=="__main__": main()
