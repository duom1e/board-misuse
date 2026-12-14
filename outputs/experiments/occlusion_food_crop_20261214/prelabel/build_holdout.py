"""Rebuild the manually pre-annotated video-frame holdout."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SOURCES = {
    "BV1264y1F7a6": "fixed",
    "BV1yz4y1d7iF": "fixed",
    "BV1Gz4y1y7UH": "moving",
}

ROWS = [
    ("BV1264y1F7a6", 780,
     "固定俯斜视角。两指在木板前上方掰开一小块食材。F766、F794可见手势延续，菜刀和圆板边缘位置稳定。",
     [("held_chicken_piece", "held", [628,127,944,497], "只圈手中黄皮和红肉，拇指挡住其左侧，板面另有鸡件。")], []),
    ("BV1264y1F7a6", 1980,
     "固定案板近景。画面中下部主要为裸露板面，刀横置在上方。当时左上角裁切处另有盘和食材，未用于负例。",
     [],
     [("bare_wood_board", "bare_board", [94,0,1203,720], "观察框主要是已经腾空的木板，顶部边缘压有刀，忽略零星残粒。"),
      ("clean_cleaver", "tool", [399,0,1027,197], "反光刀面和黑刀柄。附近另有板面，刀上无可辨食材。")]),
    ("BV1264y1F7a6", 2700,
     "固定机位。手心朝前托举小骨肉块，板上的另几块鸡肉一直不动。相邻 F2686 与 F2714 可区分托举和随后收手后的板上组。",
     [("palm_small_chicken", "held", [861,337,1057,466], "手心前右端一小块带皮鸡骨肉，受手指和运动模糊部分遮挡。"),
      ("cut_chicken_on_board", "board", [519,395,829,714], "前景圆木板上的几块鸡肉，不含掌上那块和画面较上方的零散食材。")],
     [("foreground_cleaver", "tool", [0,373,498,720], "斜入画面左下的刀刃，不含已标板上食材。")]),
    ("BV1264y1F7a6", 2940,
     "固定机位。F2926、F2940、F2954稳定显示木板上相同的切块和随后接近的手。",
     [("board_chicken_group", "board", [392,193,766,509], "板上四块较大的鸡肉作为一组，框不纳入外围残渣和刀。")],
     [("bright_cleaver_blade", "tool", [39,548,769,720], "画面下沿反光刀片，刀柄未入画。")]),
    ("BV1yz4y1d7iF", 2160,
     "固定俯拍。双手托起一组菱形胡萝卜片，F2146、F2174仍见同一手势和固定板纹。",
     [("held_carrot_slices", "held", [253,18,972,506], "两掌共同托着的橙色食材群，手指勾住食材，排除板上可能零屑。")], []),
    ("BV1Gz4y1y7UH", 2892,
     "移动片段中厨师从钢盆抓起一把食材向白盘转移。F2888 至 F2940 可见同一镜头下移和台面尺度变大。",
     [("partly_occluded_held_greens", "held", [249,219,352,342], "手上置于盆口之上的可见菜叶与浅色菜梗，手掌遮盖中部。框只圈露出的食材，未圈钢盆内食材。")], []),
    ("BV1Gz4y1y7UH", 2984,
     "移动机位在同一取景向下靠近台面，手离开白盘，菜料静置盘内。F2968 与 F2984 的台面反光、盘沿尺度可见变化。",
     [("plated_greens", "container", [246,123,623,401], "白圆盘里的菜料，排除右上钢盆和贴盘边的无食材部分。")], []),
    ("BV1Gz4y1y7UH", 5750,
     "移动记录中切至另一段分装，镜头跟随长柄勺至盆边再下移。相邻 F5745–F5755 可见勺体带出熟食，勺弯位置离开锅口。",
     [("ladle_top_food", "held", [260,85,485,196], "勺上高出锅沿的浅色固体食材，排除勺本体及下方连入锅的长条和汤汁。")], []),
]


def boxes(items, field):
    return [{"id":n,field:key,"box":coords,"details":note} for n,key,coords,note in items]


def main():
    sources={}
    frames=[]
    images=[]
    for vid,camera in SOURCES.items():
        src,= (ROOT/"待导入视频").glob(f"*{vid}*.mp4")
        with src.open("rb") as stream:
            movie_hash=hashlib.file_digest(stream,"sha256").hexdigest()
        cap=cv2.VideoCapture(str(src))
        fps=cap.get(cv2.CAP_PROP_FPS)
        wh=[int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        sources[vid]={"project_relative_path":src.relative_to(ROOT).as_posix(),"source_sha256":movie_hash,
                      "fps":fps,"native_wh":wh,"camera":camera}
        for movie,idx,note,targets,negative in ROWS:
            if movie!=vid:
                continue
            assert cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
            ok,im=cap.read()
            assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==idx+1
            assert [im.shape[1],im.shape[0]]==wh
            digest=hashlib.sha256(im.tobytes()).hexdigest()
            frames.append({"video":vid,"frame":idx,"decoded_bgr_sha256":digest,"observation":note,
                           "targets":boxes(targets,"state"),"distractors":boxes(negative,"kind")})
            tile=im.copy()
            for category, rows in (([("board",(90,240,80)),("held",(240,245,0)),("container",(250,180,40))],targets),
                                   (None,negative)):
                colors=dict(category or ())
                for name,kind,(x1,y1,x2,y2),comment in rows:
                    color=colors.get(kind,(0,120,255))
                    cv2.rectangle(tile,(x1,y1),(x2,y2),color,4)
                    cv2.putText(tile,kind,(x1+4,max(22,y1+24)),0,.8,color,2)
            tile=cv2.resize(tile,(423,240))
            tile=cv2.copyMakeBorder(tile,0,24,0,0,cv2.BORDER_CONSTANT,value=[31,29,24])
            cv2.putText(tile,f"{vid} f{idx} {camera}",(5,257),0,.48,(250,250,250),1)
            images.append(tile)
        cap.release()
    assert len(frames)==len(ROWS)
    payload={"sources":sources,"frames":frames,"scope":"Locked human localization on visually selected held, board, container targets and tool/board negatives. Targets are not exhaustive in a frame. No predictions used. Video sources disjoint from both most recent ranking cohorts."}
    (HERE/"truth.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    canvas=np.vstack([np.hstack(images[i:i+2]) for i in range(0,len(images),2)])
    cv2.imencode(".jpg",canvas,[cv2.IMWRITE_JPEG_QUALITY,94])[1].tofile(HERE/"holdout_evidence.jpg")


if __name__=="__main__":
    main()
